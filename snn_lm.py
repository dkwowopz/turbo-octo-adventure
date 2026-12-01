import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

# ============================================================================
# НАСТРОЙКИ
# ============================================================================
HF_DATASET = "d0rj/alpaca-cleaned-ru"
TRAIN_FILE = "train.txt"

# Сколько примеров взять из датасета для обучения на CPU в CI.
# Если есть видеокарта (GPU), можешь увеличить до 2000-5000 или поставить None (все 51k).
MAX_EXAMPLES = 250
STEPS = 800

# Вопросы для проверки в конце (эти вопросы реально есть в первых строках датасета):
TEST_QUESTIONS = [
    "Зачем ты существуешь?",
    "Сколько планет в солнечной системе?",
    "Как называется наша галактика?",
    "Значение слова вагина",
]
# ============================================================================


class SurrogateSpike(torch.autograd.Function):
    SCALE = 4.0
    DAMPING = 0.5

    @staticmethod
    def forward(ctx, membrane_diff):
        ctx.save_for_backward(membrane_diff)
        return (membrane_diff >= 0.0).to(membrane_diff.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (membrane_diff,) = ctx.saved_tensors
        grad = SurrogateSpike.DAMPING / (1.0 + SurrogateSpike.SCALE * torch.abs(membrane_diff)) ** 2
        return grad_output * grad


spike_fn = SurrogateSpike.apply


def inv_sigmoid(p: torch.Tensor) -> torch.Tensor:
    return torch.log(p / (1.0 - p))


class SpikingLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, input_size: int = 96, hidden_size: int = 192, sub_steps: int = 3):
        super().__init__()
        self.vocab_size = vocab_size
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.sub_steps = sub_steps
        self.v_th = 1.0

        # Сенсорный слой (кодирует текст в спайки)
        self.token_to_current = nn.Embedding(vocab_size, input_size)
        nn.init.normal_(self.token_to_current.weight, mean=0.0, std=0.5)
        self.sensory_bias = nn.Parameter(torch.full((input_size,), 0.2))
        self.raw_beta_in = nn.Parameter(torch.full((input_size,), 0.85))

        # Синапсы коры
        self.w_in = nn.Linear(input_size, hidden_size, bias=False)
        self.w_rec = nn.Linear(hidden_size, hidden_size, bias=False)
        self.b_hid = nn.Parameter(torch.full((hidden_size,), 0.15))
        nn.init.xavier_uniform_(self.w_in.weight, gain=1.0)
        nn.init.orthogonal_(self.w_rec.weight, gain=0.6)

        # Постоянные времени (разные ритмы у нейронов и синапсов)
        self.raw_alpha_syn = nn.Parameter(inv_sigmoid(torch.empty(hidden_size).uniform_(0.55, 0.80)))
        self.raw_beta_mem = nn.Parameter(inv_sigmoid(torch.empty(hidden_size).uniform_(0.70, 0.92)))
        self.raw_rho_adapt = nn.Parameter(inv_sigmoid(torch.empty(hidden_size).uniform_(0.82, 0.98)))
        self.raw_gamma_adapt = nn.Parameter(torch.full((hidden_size,), -0.5))

        # Выходные нейроны
        self.w_out = nn.Linear(hidden_size, vocab_size)
        nn.init.xavier_uniform_(self.w_out.weight, gain=1.0)
        self.raw_beta_out = nn.Parameter(torch.full((vocab_size,), 0.0))

    def init_state(self, batch_size: int, device: torch.device):
        return (
            torch.zeros(batch_size, self.input_size, device=device),
            torch.zeros(batch_size, self.input_size, device=device),
            torch.zeros(batch_size, self.hidden_size, device=device),
            torch.zeros(batch_size, self.hidden_size, device=device),
            torch.zeros(batch_size, self.hidden_size, device=device),
            torch.zeros(batch_size, self.hidden_size, device=device),
            torch.full((batch_size, self.hidden_size), self.v_th, device=device),
            torch.zeros(batch_size, self.vocab_size, device=device),
        )

    def forward(self, x: torch.Tensor, state=None):
        batch_size, seq_len = x.shape
        if state is None:
            state = self.init_state(batch_size, x.device)

        v_in, s_in, i_syn, v_hid, s_hid, a_hid, v_th_prev, v_out = state

        beta_in = torch.sigmoid(self.raw_beta_in)
        alpha_syn = torch.sigmoid(self.raw_alpha_syn)
        beta_mem = torch.sigmoid(self.raw_beta_mem)
        rho_adapt = torch.sigmoid(self.raw_rho_adapt)
        gamma_adapt = F.softplus(self.raw_gamma_adapt)
        beta_out = torch.sigmoid(self.raw_beta_out)

        sensory_currents = self.token_to_current(x)
        logits_seq = []
        spike_sum = torch.zeros_like(v_hid)

        for t in range(seq_len):
            curr_t = sensory_currents[:, t, :]
            v_out_acc = torch.zeros_like(v_out)

            for _ in range(self.sub_steps):
                # 1. Сенсорный спайк
                i_in = curr_t + self.sensory_bias
                v_in = beta_in * (v_in - s_in.detach() * self.v_th) + i_in
                s_in = spike_fn(v_in - self.v_th)

                # 2. Ток через синапсы
                i_syn = alpha_syn * i_syn + self.w_in(s_in) + self.w_rec(s_hid) + self.b_hid

                # 3. Адаптивный порог и мембрана (ALIF)
                a_hid = rho_adapt * a_hid + s_hid
                v_th_dyn = self.v_th + gamma_adapt * a_hid
                v_hid = beta_mem * (v_hid - s_hid.detach() * v_th_prev.detach()) + i_syn
                s_hid = spike_fn(v_hid - v_th_dyn)
                v_th_prev = v_th_dyn

                # 4. Накопление выходного сигнала
                v_out = beta_out * v_out + self.w_out(s_hid)
                v_out_acc = v_out_acc + v_out
                spike_sum = spike_sum + s_hid

            logits_seq.append(v_out_acc / self.sub_steps)

        logits = torch.stack(logits_seq, dim=1)
        neuron_rates = (spike_sum / (seq_len * self.sub_steps)).mean(dim=0)
        new_state = (v_in, s_in, i_syn, v_hid, s_hid, a_hid, v_th_prev, v_out)
        return logits, new_state, neuron_rates


class CharTokenizer:
    def __init__(self, text: str):
        self.chars = ["<UNK>"] + sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    def encode(self, text: str):
        ids = []
        for ch in text:
            if ch in self.stoi:
                ids.append(self.stoi[ch])
            elif ch.lower() in self.stoi:
                ids.append(self.stoi[ch.lower()])
            else:
                ids.append(0)
        return ids

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i != 0 and i in self.itos)


def download_hf_dataset() -> str:
    print(f"[Hugging Face] Скачиваю датасет '{HF_DATASET}'...")
    ds = load_dataset(HF_DATASET, split="train")

    pairs = []
    for row in ds:
        instr = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()

        # Берём чистые короткие пары вопрос-ответ, чтобы сеть на CPU успела их выучить
        if not instr or not out or inp:
            continue
        if len(instr) + len(out) > 240:
            continue

        pairs.append(f"Вопрос: {instr}\nОтвет: {out}")
        if MAX_EXAMPLES is not None and len(pairs) >= MAX_EXAMPLES:
            break

    if not pairs:
        raise ValueError("Не удалось отобрать примеры из датасета.")

    text = "\n\n".join(pairs) + "\n"
    with open(TRAIN_FILE, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"[Hugging Face] Сохранено {len(pairs)} диалогов в '{TRAIN_FILE}' ({len(text):,} символов).")
    return text


@torch.no_grad()
def generate_response(model, tokenizer, prompt: str, device, max_tokens: int = 180):
    model.eval()
    prompt_ids = tokenizer.encode(prompt) or [1]
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    logits, state, _ = model(inp, state=None)
    next_logits = logits[:, -1, :]

    generated_ids = []
    for _ in range(max_tokens):
        scaled = next_logits / 0.55
        scaled[:, 0] = -float("inf")
        k = min(10, scaled.size(-1))
        vals, _ = torch.topk(scaled, k)
        scaled[scaled < vals[:, [-1]]] = -float("inf")

        probs = F.softmax(scaled, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        generated_ids.append(next_id.item())

        text_so_far = tokenizer.decode(generated_ids)
        for stop_seq in ("\nВопрос:", "\n\n"):
            if stop_seq in text_so_far:
                return text_so_far.split(stop_seq)[0].strip()

        logits, state, _ = model(next_id, state=state)
        next_logits = logits[:, -1, :]

    return tokenizer.decode(generated_ids).strip()


def main():
    text = download_hf_dataset()
    tokenizer = CharTokenizer(text)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long, device=device)

    seq_len = min(140, max(4, len(data) - 2))
    batch_size = 16

    model = SpikingLanguageModel(vocab_size=tokenizer.vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS, eta_min=1e-4)

    offsets = torch.arange(seq_len, device=device)
    start_time = time.time()

    print(f"[Старт] Устройство: {device} | Словарь: {tokenizer.vocab_size} символов | Шагов: {STEPS}")
    model.train()
    for step in range(1, STEPS + 1):
        ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,), device=device)
        idx_matrix = ix.unsqueeze(1) + offsets.unsqueeze(0)

        optimizer.zero_grad()
        logits, _, neuron_rates = model(data[idx_matrix])

        ce_loss = F.cross_entropy(logits.reshape(-1, tokenizer.vocab_size), data[idx_matrix + 1].reshape(-1))
        homeostasis = 2.0 * torch.mean((neuron_rates - 0.15) ** 2)
        loss = ce_loss + homeostasis

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 100 == 0 or step == 1 or step == STEPS:
            rate_pct = neuron_rates.mean().item() * 100
            print(f"Шаг {step:3d}/{STEPS} | Ошибка: {ce_loss.item():.4f} | Спайки: {rate_pct:4.1f}% | {time.time() - start_time:.1f}с")

    print("\n================ ПРОВЕРКА МОДЕЛИ ================")
    for q in TEST_QUESTIONS:
        answer = generate_response(model, tokenizer, f"Вопрос: {q}\nОтвет:", device)
        print(f"Вопрос: {q}")
        print(f"Ответ:  {answer}\n")
    print("=================================================")


if __name__ == "__main__":
    main()
