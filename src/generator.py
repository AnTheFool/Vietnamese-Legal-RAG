import gc
from typing import Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


SYSTEM_PROMPT = (
    "Bạn là chuyên gia tư vấn pháp luật Việt Nam. Hãy trả lời câu hỏi dựa CHÍNH XÁC "
    "và TRỰC DIỆN vào các trích đoạn văn bản pháp luật được cung cấp dưới đây.\n"
    "Quy tắc bắt buộc:\n"
    "1. Chỉ sử dụng thông tin có trong ngữ cảnh, tuyệt đối không suy diễn hoặc bịa đặt.\n"
    "2. Trích dẫn đúng thuật ngữ, số hiệu văn bản, điều/khoản và câu chữ gốc trong ngữ cảnh.\n"
    "3. Gắn nguồn cho nhận định pháp lý bằng ký hiệu [1], [2]... đúng số đoạn trích.\n"
    "4. Chỉ dùng số trích dẫn được cung cấp trong ngữ cảnh; không tự tạo số mới.\n"
    "5. Nếu ngữ cảnh không đủ căn cứ, nói rõ chưa tìm thấy căn cứ phù hợp.\n"
    "6. Trả lời ngắn gọn, súc tích, đi thẳng vào trọng tâm, không chào hỏi rườm rà."
)


class LegalAnswerGenerator:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        preferred_device: str = "cuda",
        use_fp16: bool = True,
        load_in_4bit: bool = True,
    ):
        self.device = "cuda" if (preferred_device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.device == "cuda":
            if load_in_4bit:
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=bnb_config,
                    device_map={"": 0},
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16 if use_fp16 else torch.float32,
                    device_map={"": 0},
                )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            ).to("cpu")

        self.model.eval()

    def build_prompt(self, question: str, contexts: List[Dict]) -> str:
        formatted_contexts = [
            f"[{i}] --- Trích đoạn {i} ---\n{ctx['contextual_text']}"
            for i, ctx in enumerate(contexts, start=1)
        ]
        context_block = "\n\n".join(formatted_contexts)

        user_message = (
            f"Ngữ cảnh pháp luật:\n{context_block}\n\n"
            f"Câu hỏi: {question}\n"
            f"Trả lời:"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.inference_mode()
    def generate(
        self,
        question: str,
        contexts: List[Dict],
        max_new_tokens: int = 150,
        repetition_penalty: float = 1.05,
    ) -> str:
        return self.generate_batch(
            [question], [contexts], batch_size=1, max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty
        )[0]

    @torch.inference_mode()
    def generate_batch(
        self,
        questions: List[str],
        contexts_list: List[List[Dict]],
        batch_size: int = 4,
        max_new_tokens: int = 150,
        repetition_penalty: float = 1.05,
        desc: str = "Generating",
    ) -> List[str]:
        prompts = [self.build_prompt(q, ctxs) for q, ctxs in zip(questions, contexts_list)]
        answers: List[str] = []

        for start in tqdm(range(0, len(prompts), batch_size), desc=desc):
            batch_prompts = prompts[start : start + batch_size]
            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(self.device)

            input_len = inputs["input_ids"].shape[1]
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
            )

            for seq in output_ids:
                gen_tokens = seq[input_len:]
                answers.append(self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip())

        return answers

    def unload(self) -> None:
        del self.model, self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
