import os
import time
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. Суррогатный спайк (бинарный импульс вперед, гладкий градиент назад)
# ============================================================================
class SurrogateSpike(torch.autograd.Function):
    SCALE = 4.0     # крутизна суррогатной функции (SuperSpike)
    DAMPING = 0.5   # демпфирование для стабильности сквозь сотни тиков

    @staticmethod
    def forward(ctx, membrane_diff):
        ctx.save_for_backward(membrane_diff)
        # Биологический спайк: ровно 0 или 1 (выстрелил / промолчал)
        return (membrane_diff >= 0.0).to(membrane_diff.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (membrane_diff,) = ctx.saved_tensors
        # Производная Fast-Sigmoid: 1 / (1 + k * |V - V_th|)^2
        grad = SurrogateSpike.DAMPING / (1.0 + SurrogateSpike.SCALE * torch.abs(membrane_diff)) ** 2
        return grad_output * grad


spike_fn = SurrogateSpike.apply


def inv_sigmoid(p: torch.Tensor) -> torch.Tensor:
    return torch.log(p / (1.0 - p))


# ============================================================================
# 2. Архитектура спайковой языковой модели (Sensory -> CUBA-ALIF Cortex -> Readout)
# ============================================================================
class SpikingLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, input_size: int = 128, hidden_size: int = 256, sub_steps: int = 4):
        super().__init__()
        self.vocab_size = vocab_size
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.sub_steps = sub_steps
        self.v_th = 1.0  # базовый порог потенциала действия

        # --- Сенсорный слой (перевод символов в токи и входные спайки) ---
        self.token_to_current = nn.Embedding(vocab_size, input_size)
        nn.init.normal_(self.token_to_current.weight, mean=0.0, std=0.5)
        self.sensory_bias = nn.Parameter(torch.full((input_size,), 0.2))
        self.raw_beta_in = nn.Parameter(torch.full((input_size,), 0.85))  # ~0.70

        # --- Синапсы коры (Current-Based / CUBA) ---
        self.w_in = nn.Linear(input_size, hidden_size, bias=False)
        self.w_rec = nn.Linear(hidden_size, hidden_size, bias=False)
        self.b_hid = nn.Parameter(torch.full((hidden_size,), 0.15))

        nn.init.xavier_uniform_(self.w_in.weight, gain=1.0)
        nn.init.orthogonal_(self.w_rec.weight, gain=0.6)

        # Обучаемые постоянные времени (у каждого нейрона свой ритм, как в мозге)
        alpha_init = torch.empty(hidden_size).uniform_(0.55, 0.80)
        beta_init = torch.empty(hidden_size).uniform_(0.70, 0.92)
        rho_init = torch.empty(hidden_size).uniform_(0.82, 0.98)  # медленная адаптация = долгая память

        self.raw_alpha_syn = nn.Parameter(inv_sigmoid(alpha_init))
        self.raw_beta_mem = nn.Parameter(inv_sigmoid(beta_init))
        self.raw_rho_adapt = nn.Parameter(inv_sigmoid(rho_init))
        self.raw_gamma_adapt = nn.Parameter(torch.full((hidden_size,), -0.5))  # сила адаптации порога

        # --- Речевой выходной слой (интегратор мембранного потенциала) ---
        self.w_out = nn.Linear(hidden_size, vocab_size)
        nn.init.xavier_uniform_(self.w_out.weight, gain=1.0)
        self.raw_beta_out = nn.Parameter(torch.full((vocab_size,), 0.0))  # ~0.50

    def init_state(self, batch_size: int, device: torch.device):
        v_in = torch.zeros(batch_size, self.input_size, device=device)
        s_in = torch.zeros(batch_size, self.input_size, device=device)
        i_syn = torch.zeros(batch_size, self.hidden_size, device=device)
        v_hid = torch.zeros(batch_size, self.hidden_size, device=device)
        s_hid = torch.zeros(batch_size, self.hidden_size, device=device)
        a_hid = torch.zeros(batch_size, self.hidden_size, device=device)
        v_th_prev = torch.full((batch_size, self.hidden_size), self.v_th, device=device)
        v_out = torch.zeros(batch_size, self.vocab_size, device=device)
        return (v_in, s_in, i_syn, v_hid, s_hid, a_hid, v_th_prev, v_out)

    def forward(self, x: torch.Tensor, state=None):
        batch_size, seq_len = x.shape
        if state is None:
            state = self.init_state(batch_size, x.device)

        v_in, s_in, i_syn, v_hid, s_hid, a_hid, v_th_prev, v_out = state

        # Вычисляем физические коэффициенты затухания в [0, 1]
        beta_in = torch.sigmoid(self.raw_beta_in)
        alpha_syn = torch.sigmoid(self.raw_alpha_syn)
        beta_mem = torch.sigmoid(self.raw_beta_mem)
        rho_adapt = torch.sigmoid(self.raw_rho_adapt)
        gamma_adapt = F.softplus(self.raw_gamma_adapt)
        beta_out = torch.sigmoid(self.raw_beta_out)

        # Сенсорные токи для всей последовательности
        sensory_currents = self.token_to_current(x)  # [B, T, input_size]

        logits_seq = []
        spike_sum = torch.zeros_like(v_hid)

        for t in range(seq_len):
            curr_t = sensory_currents[:, t, :]
            v_out_acc = torch.zeros_like(v_out)

            # Микро-тики биологического времени на один символ
            for _ in range(self.sub_steps):
                # 1. Сенсорные нейроны (LIF)
                i_in = curr_t + self.sensory_bias
                v_in = beta_in * (v_in - s_in.detach() * self.v_th) + i_in
                s_in = spike_fn(v_in - self.v_th)

                # 2. Постсинаптические токи (CUBA-синапсы принимают только спайки 0/1)
                i_syn = alpha_syn * i_syn + self.w_in(s_in) + self.w_rec(s_hid) + self.b_hid

                # 3. Адаптация порога нейронов (рабочая память коры)
                a_hid = rho_adapt * a_hid + s_hid
                v_th_dyn = self.v_th + gamma_adapt * a_hid

                # 4. Мембранный потенциал ALIF-нейронов и генерация спайков
                v_hid = beta_mem * (v_hid - s_hid.detach() * v_th_prev.detach()) + i_syn
                s_hid = spike_fn(v_hid - v_th_dyn)
                v_th_prev = v_th_dyn

                # 5. Выходные нейроны интегрируют спайки в логиты
                v_out = beta_out * v_out + self.w_out(s_hid)
                v_out_acc = v_out_acc + v_out
                spike_sum = spike_sum + s_hid

            logits_seq.append(v_out_acc / self.sub_steps)

        logits = torch.stack(logits_seq, dim=1)  # [B, T, vocab_size]
        # Средняя частота спайков по каждому нейрону: [hidden_size]
        neuron_rates = (spike_sum / (seq_len * self.sub_steps)).mean(dim=0)
        new_state = (v_in, s_in, i_syn, v_hid, s_hid, a_hid, v_th_prev, v_out)
        return logits, new_state, neuron_rates


# ============================================================================
# 3. Токенизатор (посимвольный, поддерживает любой алфавит в train.txt)
# ============================================================================
class CharTokenizer:
    UNK_TOKEN = "<UNK>"

    def __init__(self, chars=None, text: str = None):
        if chars is not None:
            self.chars = chars
        elif text is not None:
            unique_chars = sorted(list(set(text)))
            self.chars = [self.UNK_TOKEN] + unique_chars
        else:
            raise ValueError("Нужно передать либо chars, либо text.")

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
                ids.append(0)  # <UNK>
        return ids

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i != 0 and i in self.itos)


# ============================================================================
# 4. Создание демонстрационного train.txt, если файл еще не создан
# ============================================================================
SAMPLE_TRAIN_TEXT = """Вопрос: Привет!
Ответ: Привет! Я языковая модель на спайковых нейронах.

Вопрос: Кто ты?
Ответ: Я цифровой мозг из импульсных нейронов и синапсов.

Вопрос: Как ты работаешь?
Ответ: Мои нейроны копят заряд на мембране и передают спайки по синапсам.

Вопрос: Что такое спайк?
Ответ: Спайк — это короткий электрический импульс, когда заряд достигает порога.

Вопрос: Зачем нужны синапсы?
Ответ: Синапсы соединяют нейроны и хранят вес памяти.

Вопрос: Как ты запоминаешь текст?
Ответ: Благодаря рекуррентным синапсам и адаптивному порогу нейронов.

Вопрос: У тебя есть чувства?
Ответ: Нет, я математическая модель нейросети, но я умею отвечать на вопросы.

Вопрос: Расскажи о мозге.
Ответ: Биологический мозг тратит мало энергии, потому что нейроны молчат большую часть времени.

Вопрос: Какая сегодня погода?
Ответ: Я не вижу окно, но надеюсь, что за ним солнечно и тепло.

Вопрос: Ты любишь учиться?
Ответ: Да, на данных из train.txt мои синапсы настраиваются точнее.

Вопрос: Что такое нейросеть?
Ответ: Это сеть связанных нейронов, способная находить закономерности в данных.

Вопрос: Зачем нужен гомеостаз?
Ответ: Гомеостаз не даёт нейронам замолчать или спайковать слишком часто.

Вопрос: Сколько у тебя слоев?
Ответ: У меня сенсорный слой, рекуррентная кора из ALIF-нейронов и выходной слой.

Вопрос: Пока!
Ответ: До встречи! Возвращайся с новыми вопросами.

Вопрос: Спасибо за помощь!
Ответ: Всегда рад помочь! Обращайся ещё.
"""


def ensure_train_file(path: str):
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(SAMPLE_TRAIN_TEXT.strip() + "\n")
        print(f"[Info] Файл '{path}' не найден — создан демонстрационный датасет для диалогов.")


# ============================================================================
# 5. Генерация ответа (с сохранением состояния мембран и синапсов!)
# ============================================================================
@torch.no_grad()
def generate_response(
    model: SpikingLanguageModel,
    tokenizer: CharTokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 160,
    temperature: float = 0.6,
    top_k: int = 10,
    qa_mode: bool = False,
):
    model.eval()
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        prompt_ids = [1]

    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # Прогоняем весь запрос через спайки, формируя "рабочую память" в коре
    logits, state, _ = model(inp, state=None)
    next_logits = logits[:, -1, :]

    generated_ids = []
    for _ in range(max_new_tokens):
        scaled = next_logits / max(temperature, 1e-5)
        scaled[:, 0] = -float("inf")  # запрещаем <UNK>

        if top_k is not None and top_k > 0:
            k = min(top_k, scaled.size(-1))
            vals, _ = torch.topk(scaled, k)
            scaled[scaled < vals[:, [-1]]] = -float("inf")

        probs = F.softmax(scaled, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)  # [1, 1]
        generated_ids.append(next_id.item())

        text_so_far = tokenizer.decode(generated_ids)
        if qa_mode:
            for stop_seq in ("\nВопрос:", "\n\n"):
                if stop_seq in text_so_far:
                    return text_so_far.split(stop_seq)[0].strip()

        # Передаем сгенерированный символ обратно в мозг, сохраняя состояние мембран
        logits, state, _ = model(next_id, state=state)
        next_logits = logits[:, -1, :]

    return tokenizer.decode(generated_ids).strip()


# ============================================================================
# 6. Цикл обучения
# ============================================================================
def train(args):
    ensure_train_file(args.data)
    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()

    if len(text) < 20:
        raise ValueError(f"Файл '{args.data}' слишком короткий! Добавьте больше текста.")

    qa_mode = ("Вопрос:" in text) and ("Ответ:" in text)
    tokenizer = CharTokenizer(text=text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    data = data.to(device)
    seq_len = min(args.seq_len, max(4, len(data) - 2))

    model = SpikingLanguageModel(
        vocab_size=tokenizer.vocab_size,
        input_size=args.input_size,
        hidden_size=args.hidden_size,
        sub_steps=args.sub_steps,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Мозг] Устройство: {device} | Словарь: {tokenizer.vocab_size} символов | Параметров: {total_params:,}")
    print(f"[Мозг] Режим датасета: {'Вопрос-Ответ' if qa_mode else 'Продолжение текста'} | Символов в {args.data}: {len(text):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.05)

    offsets = torch.arange(seq_len, device=device)
    start_time = time.time()

    model.train()
    for step in range(1, args.steps + 1):
        ix = torch.randint(0, len(data) - seq_len - 1, (args.batch_size,), device=device)
        idx_matrix = ix.unsqueeze(1) + offsets.unsqueeze(0)
        x_batch = data[idx_matrix]
        y_batch = data[idx_matrix + 1]

        optimizer.zero_grad()
        logits, _, neuron_rates = model(x_batch)

        ce_loss = F.cross_entropy(logits.reshape(-1, tokenizer.vocab_size), y_batch.reshape(-1))
        # Биологический гомеостаз: целимся в ~15% спайковой активности
        homeostasis_loss = 2.0 * torch.mean((neuron_rates - 0.15) ** 2)
        loss = ce_loss + homeostasis_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            elapsed = time.time() - start_time
            avg_spike_pct = neuron_rates.mean().item() * 100.0
            print(
                f"Шаг {step:4d}/{args.steps} | "
                f"CE Loss: {ce_loss.item():.4f} | "
                f"Активность спайков: {avg_spike_pct:5.2f}% | "
                f"Время: {elapsed:.1f}с"
            )

    # Сохраняем обученную модель (только базовые типы для совместимости с PyTorch 2.6+)
    checkpoint = {
        "model_state": model.state_dict(),
        "chars": tokenizer.chars,
        "qa_mode": qa_mode,
        "config": {
            "input_size": args.input_size,
            "hidden_size": args.hidden_size,
            "sub_steps": args.sub_steps,
        },
    }
    torch.save(checkpoint, args.save_path)
    print(f"\n[Готово] Синаптические веса сохранены в '{args.save_path}'.")
    return model, tokenizer, qa_mode, device


# ============================================================================
# 7. Интерактивный чат
# ============================================================================
def chat_loop(model, tokenizer, qa_mode: bool, device: torch.device, temperature: float):
    print("\n" + "=" * 60)
    print("Чат со спайковой языковой моделью запущен!")
    if qa_mode:
        print("Формат: введите вопрос, модель сама подставит 'Вопрос: ... / Ответ:'")
    else:
        print("Формат: введите начало фразы, модель продолжит текст.")
    print("Для выхода введите 'exit' или 'выход'.")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nВы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "выход"}:
            break

        if qa_mode and not user_input.startswith("Вопрос:"):
            prompt = f"Вопрос: {user_input}\nОтвет:"
        else:
            prompt = user_input

        answer = generate_response(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            temperature=temperature,
            qa_mode=qa_mode,
        )
        print(f"Мозг (SNN): {answer}")


def main():
    parser = argparse.ArgumentParser(description="Спайковая языковая модель (ALIF + CUBA) на train.txt")
    parser.add_argument("--data", type=str, default="train.txt", help="Путь к файлу с данными")
    parser.add_argument("--save_path", type=str, default="snn_brain.pt", help="Куда сохранять веса")
    parser.add_argument("--chat", action="store_true", help="Только чат без повторного обучения")
    parser.add_argument("--steps", type=int, default=1000, help="Количество шагов обучения")
    parser.add_argument("--batch_size", type=int, default=16, help="Размер батча")
    parser.add_argument("--seq_len", type=int, default=128, help="Длина окна обучения (символы)")
    parser.add_argument("--input_size", type=int, default=128, help="Число сенсорных нейронов")
    parser.add_argument("--hidden_size", type=int, default=256, help="Число нейронов коры")
    parser.add_argument("--sub_steps", type=int, default=4, help="Число спайковых тиков на символ")
    parser.add_argument("--lr", type=float, default=2e-3, help="Скорость обучения")
    parser.add_argument("--temperature", type=float, default=0.55, help="Температура генерации")
    parser.add_argument("--log_every", type=int, default=100, help="Частота вывода логов")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Устройство")
    args = parser.parse_args()

    if args.chat:
        if not os.path.exists(args.save_path):
            raise FileNotFoundError(f"Файл модели '{args.save_path}' не найден. Сначала обучите сеть без --chat.")
        device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else "cpu")
        ckpt = torch.load(args.save_path, map_location=device, weights_only=True)
        tokenizer = CharTokenizer(chars=ckpt["chars"])
        cfg = ckpt["config"]
        model = SpikingLanguageModel(
            vocab_size=tokenizer.vocab_size,
            input_size=cfg["input_size"],
            hidden_size=cfg["hidden_size"],
            sub_steps=cfg["sub_steps"],
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        qa_mode = ckpt.get("qa_mode", False)
    else:
        model, tokenizer, qa_mode, device = train(args)

    chat_loop(model, tokenizer, qa_mode, device, args.temperature)


if __name__ == "__main__":
    main()
