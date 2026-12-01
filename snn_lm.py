import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# НАСТРОЙКИ (меняй под себя)
# ============================================================================
TRAIN_FILE = "train.txt"
STEPS = 600  # сколько шагов учиться (на 2-ядерном CPU в CI это ~1 минута)

# На какие вопросы модель должна ответить после обучения (выведется в лог CI):
TEST_QUESTIONS = [
    "Ты хуйло",
    "Что такое конфетка",
    "Скажи что-угодно",
    "Зачем ты существуешь?",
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

        # Сенсорные нейроны (кодируют текст в спайки)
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

        # Биологические постоянные времени нейронов и синапсов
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

                # 3. Адаптивный порог и мембрана нейрона (ALIF)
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


FALLBACK_TEXT = """Вопрос: Привет!
Ответ: Привет! Я спайковая нейросеть.

Вопрос: Кто ты?
Ответ: Я цифровой мозг из нейронов и синапсов.

Вопрос: Как ты работаешь?
Ответ: Мои нейроны копят заряд и передают спайки.

Вопрос: Что такое спайк?
Ответ: Спайк — это короткий импульс нейрона.

Вопрос: Зачем нужны синапсы?
Ответ: Синапсы соединяют нейроны и хранят память.
"""


@torch.no_grad()
def generate_response(model, tokenizer, prompt: str, device, qa_mode: bool, max_tokens: int = 140):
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
        if qa_mode:
            for stop_seq in ("\nВопрос:", "\n\n"):
                if stop_seq in text_so_far:
                    return text_so_far.split(stop_seq)[0].strip()

        logits, state, _ = model(next_id, state=state)
        next_logits = logits[:, -1, :]

    return tokenizer.decode(generated_ids).strip()


def main():
    if os.path.exists(TRAIN_FILE):
        with open(TRAIN_FILE, "r", encoding="utf-8") as f:
            text = f.read()
        print(f"[Данные] Загружен файл {TRAIN_FILE} ({len(text)} символов).")
    else:
        text = FALLBACK_TEXT
        print(f"[Данные] Файл {TRAIN_FILE} не найден, использую встроенный пример.")

    if len(text) < 20:
        raise ValueError("В train.txt слишком мало текста! Добавь хотя бы пару предложений.")

    qa_mode = ("Вопрос:" in text) and ("Ответ:" in text)
    tokenizer = CharTokenizer(text)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long, device=device)

    seq_len = min(96, max(4, len(data) - 2))
    batch_size = 16

    model = SpikingLanguageModel(vocab_size=tokenizer.vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS, eta_min=1e-4)

    offsets = torch.arange(seq_len, device=device)
    start_time = time.time()

    print(f"[Старт] Устройство: {device} | Начинаю обучение ({STEPS} шагов)...")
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
        prompt = f"Вопрос: {q}\nОтвет:" if qa_mode else q
        answer = generate_response(model, tokenizer, prompt, device, qa_mode)
        print(f"Запрос: {q}")
        print(f"Ответ:  {answer}\n")
    print("=================================================")


if __name__ == "__main__":
    main()
