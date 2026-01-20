uv run -m lora.main inference -p outputs/banking77/checkpoint-epoch-5.pt -q "I am still waiting for my card."

uv run -m lora.main inference -p outputs/banking77/checkpoint-epoch-5.pt -q "I am still waiting for my card to validate my bank transfer."

uv run -m lora.main demo -p outputs/banking77/checkpoint-epoch-5.pt -n 5
