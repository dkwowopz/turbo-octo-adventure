import os
import re
import time
import ctypes
import subprocess
import numpy as np
from datasets import load_dataset

# ============================================================================
# НАСТРОЙКИ БИОЛОГИЧЕСКОГО МОЗГА
# ============================================================================
N_NEURONS = 1_000_000          # 1 миллион нейронов
TARGET_SYNAPSES_PER_NEURON = 1000  # 1000 синапсов на нейрон -> 1 МИЛЛИАРД синапсов
ASSEMBLY_SIZE = 400            # сколько нейронов коры кодируют одно слово
SENSORY_POOL = 400_000         # 0..399k: речевая кора, 400k..799k: ассоциации, 800k..999k: тормозные

HF_DATASET = "d0rj/alpaca-cleaned-ru"
MAX_EXAMPLES = 200             # сколько диалогов пропустить через кору
EPOCHS = 3                     # сколько раз прочитать данные (STDP учится быстро)

TEST_QUESTIONS = [
    "Какая столица Франции?",
    "Что означает ДНК?",
    "Чему равно произведение 6 и 2?",
    "Найдите столицу Испании.",
]
# ============================================================================

CPP_CODE = r"""
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <new>
#include <omp.h>

static uint32_t g_N = 0;
static uint32_t g_N_exc = 0;
static uint32_t g_K = 0;

// 1 миллиард синапсов в плотном упакованном виде (~4.66 GiB)
static uint32_t* g_targets = nullptr;
static int8_t*   g_weights = nullptr;

// Состояния 1 000 000 нейронов
static std::vector<float>    g_v_mem;
static std::vector<int32_t>  g_i_syn;
static std::vector<int32_t>  g_last_spike;
static std::vector<uint8_t>  g_fired_curr;
static std::vector<uint8_t>  g_is_stim;

static std::vector<uint32_t> g_active_curr;
static std::vector<uint32_t> g_active_prev1;
static std::vector<uint32_t> g_active_prev2;
static std::vector<uint32_t> g_active_prev3;

static int32_t  g_tick = 1;
static uint64_t g_total_spikes = 0;
static uint64_t g_stdp_updates = 0;

static constexpr float DECAY_V   = 0.55f;
static constexpr float V_TH      = 1.00f;
static constexpr float SYN_SCALE = 0.006f;

extern "C" int init_brain(uint32_t n_neurons, uint32_t k_synapses, uint64_t seed) {
    g_N = n_neurons;
    g_N_exc = (uint32_t)(n_neurons * 0.8); // Закон Дейла: 80% возбуждающие, 20% тормозные
    g_K = k_synapses;

    size_t total_syn = (size_t)g_N * (size_t)g_K;
    try {
        g_targets = new uint32_t[total_syn];
        g_weights = new int8_t[total_syn];

        g_v_mem.assign(g_N, 0.0f);
        g_i_syn.assign(g_N, 0);
        g_last_spike.assign(g_N, -100);
        g_fired_curr.assign(g_N, 0);
        g_is_stim.assign(g_N, 0);
    } catch (const std::bad_alloc&) {
        delete[] g_targets; g_targets = nullptr;
        delete[] g_weights; g_weights = nullptr;
        return -1;
    }

    // Параллельное построение 1 млрд случайных синапсов (xorshift64*)
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        uint64_t rng = seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(tid + 1));
        if (rng == 0) rng = 0x123456789ABCDEFULL;

        #pragma omp for schedule(static)
        for (uint32_t u = 0; u < g_N; ++u) {
            size_t base = (size_t)u * (size_t)g_K;
            bool is_exc = (u < g_N_exc);
            for (uint32_t j = 0; j < g_K; ++j) {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                uint64_t r = rng * 0x2545F4914F6CDD1DULL;

                g_targets[base + j] = (uint32_t)((r >> 16) % g_N);
                if (is_exc) {
                    g_weights[base + j] = (int8_t)(2 + (r & 3));     // +2 .. +5
                } else {
                    g_weights[base + j] = -(int8_t)(10 + (r & 7));   // -10 .. -17
                }
            }
        }
    }

    g_active_curr.clear();
    g_active_prev1.clear();
    g_active_prev2.clear();
    g_active_prev3.clear();
    g_tick = 1;
    g_total_spikes = 0;
    g_stdp_updates = 0;
    return 0;
}

extern "C" void reset_state() {
    std::fill(g_v_mem.begin(), g_v_mem.end(), 0.0f);
    std::fill(g_i_syn.begin(), g_i_syn.end(), 0);
    std::fill(g_last_spike.begin(), g_last_spike.end(), -100);
    std::fill(g_fired_curr.begin(), g_fired_curr.end(), 0);
    std::fill(g_is_stim.begin(), g_is_stim.end(), 0);
    g_active_curr.clear();
    g_active_prev1.clear();
    g_active_prev2.clear();
    g_active_prev3.clear();
    g_tick = 1;
}

static void run_stdp_trace(const std::vector<uint32_t>& pre_list, int32_t ltp, bool apply_ltd) {
    size_t n_pre = std::min(pre_list.size(), (size_t)4000);
    uint64_t local_updates = 0;

    #pragma omp parallel for reduction(+:local_updates) schedule(dynamic, 64)
    for (size_t idx = 0; idx < n_pre; ++idx) {
        uint32_t u = pre_list[idx];
        if (u >= g_N_exc) continue; // Пластичность возбуждающих синапсов коры

        size_t base = (size_t)u * (size_t)g_K;
        for (uint32_t j = 0; j < g_K; ++j) {
            uint32_t v = g_targets[base + j];
            if (g_fired_curr[v]) {
                int32_t w = (int32_t)g_weights[base + j] + ltp;
                g_weights[base + j] = (int8_t)(w > 127 ? 127 : w);
                local_updates++;
            } else if (apply_ltd && ((u + j + (uint32_t)g_tick) & 63) == 0) {
                // Гомеостатическое ослабление (LTD), чтобы веса не забивались в потолок
                int8_t w = g_weights[base + j];
                if (w > 2) g_weights[base + j] = w - 1;
            }
        }
    }
    g_stdp_updates += local_updates;
}

extern "C" void apply_word(
    const uint32_t* stim_neurons,
    uint32_t n_stim,
    int is_train,
    int ltp_base
) {
    std::memset(g_fired_curr.data(), 0, g_N);
    for (uint32_t k = 0; k < n_stim; ++k) {
        uint32_t u = stim_neurons[k];
        if (u < g_N) g_is_stim[u] = 1;
    }

    // Глобальная тормозная обратная связь коры (предотвращает эпилепсию)
    float global_inh = 0.0f;
    if (g_active_prev1.size() > 1800) {
        global_inh = (float)(g_active_prev1.size() - 1800) * 0.0004f;
    }

    g_active_curr.clear();

    // 1. Обновление мембран 1 000 000 нейронов (параллельно)
    #pragma omp parallel
    {
        std::vector<uint32_t> local_fired;
        local_fired.reserve(1024);

        #pragma omp for schedule(static) nowait
        for (uint32_t i = 0; i < g_N; ++i) {
            float syn = (float)g_i_syn[i] * SYN_SCALE;
            g_i_syn[i] /= 2; // Спад постсинаптического тока

            float v = DECAY_V * g_v_mem[i] + syn - global_inh;
            if (v < -2.0f) v = -2.0f;

            if (g_is_stim[i] || (v >= V_TH && (g_tick - g_last_spike[i]) > 2)) {
                g_v_mem[i] = 0.0f;
                g_last_spike[i] = g_tick;
                g_fired_curr[i] = 1;
                local_fired.push_back(i);
            } else {
                g_v_mem[i] = v;
            }
        }

        #pragma omp critical
        {
            g_active_curr.insert(g_active_curr.end(), local_fired.begin(), local_fired.end());
        }
    }

    for (uint32_t k = 0; k < n_stim; ++k) {
        uint32_t u = stim_neurons[k];
        if (u < g_N) g_is_stim[u] = 0;
    }

    g_total_spikes += g_active_curr.size();

    // 2. Биологическое обучение STDP (если идёт обучение)
    if (is_train) {
        run_stdp_trace(g_active_prev1, ltp_base, true);
        run_stdp_trace(g_active_prev2, ltp_base / 2, false);
        run_stdp_trace(g_active_prev3, ltp_base / 4, false);
    }

    // Сдвиг следов рабочей памяти во времени
    g_active_prev3 = std::move(g_active_prev2);
    g_active_prev2 = std::move(g_active_prev1);
    g_active_prev1 = std::move(g_active_curr);

    // 3. Событийная передача спайков ТОЛЬКО от выстреливших нейронов
    size_t n_prop = std::min(g_active_prev1.size(), (size_t)6000);
    for (size_t idx = 0; idx < n_prop; ++idx) {
        uint32_t u = g_active_prev1[idx];
        size_t base = (size_t)u * (size_t)g_K;
        for (uint32_t j = 0; j < g_K; ++j) {
            g_i_syn[g_targets[base + j]] += (int32_t)g_weights[base + j];
        }
    }

    g_tick++;
}

extern "C" void score_words(
    const uint32_t* assemblies,
    uint32_t vocab_size,
    uint32_t assembly_size,
    float* out_scores
) {
    #pragma omp parallel for schedule(static)
    for (uint32_t w = 0; w < vocab_size; ++w) {
        size_t base = (size_t)w * (size_t)assembly_size;
        double sum = 0.0;
        for (uint32_t a = 0; a < assembly_size; ++a) {
            uint32_t u = assemblies[base + a];
            sum += (double)(DECAY_V * g_v_mem[u] + (float)g_i_syn[u] * SYN_SCALE);
        }
        out_scores[w] = (float)(sum / (double)assembly_size);
    }
}

extern "C" uint64_t get_total_spikes() { return g_total_spikes; }
extern "C" uint64_t get_stdp_updates() { return g_stdp_updates; }

extern "C" void free_brain() {
    delete[] g_targets; g_targets = nullptr;
    delete[] g_weights; g_weights = nullptr;
}
"""

TOKEN_PATTERN = re.compile(r" ?[А-Яа-яЁёA-Za-z0-9]+|\n+| ?[^\s]")


def get_available_ram_bytes() -> int:
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb * 1024
    except Exception:
        pass
    return 12 * 1024**3


def compile_cpp_brain() -> ctypes.CDLL:
    with open("brain_sim.cpp", "w", encoding="utf-8") as f:
        f.write(CPP_CODE)
    print("[Компиляция] Собираю C++/OpenMP ядро для 1 млрд синапсов...")
    subprocess.run(
        ["g++", "-O3", "-fopenmp", "-shared", "-fPIC", "brain_sim.cpp", "-o", "brain_sim.so"],
        check=True,
    )
    lib = ctypes.CDLL("./brain_sim.so")
    lib.init_brain.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64]
    lib.init_brain.restype = ctypes.c_int
    lib.reset_state.argtypes = []
    lib.apply_word.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int, ctypes.c_int]
    lib.score_words.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
    ]
    lib.get_total_spikes.restype = ctypes.c_uint64
    lib.get_stdp_updates.restype = ctypes.c_uint64
    lib.free_brain.argtypes = []
    return lib


class WordTokenizer:
    def __init__(self, text: str):
        unique_tokens = sorted(list(set(TOKEN_PATTERN.findall(text))))
        self.tokens = ["<UNK>"] + unique_tokens
        self.stoi = {tok: i for i, tok in enumerate(self.tokens)}
        self.itos = {i: tok for i, tok in enumerate(self.tokens)}
        self.vocab_size = len(self.tokens)

    def encode(self, text: str):
        ids = []
        for tok in TOKEN_PATTERN.findall(text):
            if tok in self.stoi:
                ids.append(self.stoi[tok])
            elif tok.lower() in self.stoi:
                ids.append(self.stoi[tok.lower()])
            elif tok.strip() in self.stoi:
                ids.append(self.stoi[tok.strip()])
            elif tok.strip().lower() in self.stoi:
                ids.append(self.stoi[tok.strip().lower()])
            else:
                ids.append(0)
        return ids


def download_pairs():
    print(f"[Hugging Face] Скачиваю '{HF_DATASET}'...")
    ds = load_dataset(HF_DATASET, split="train")
    pairs = []
    for row in ds:
        instr = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        if not instr or not out or inp or len(instr) + len(out) > 220:
            continue
        pairs.append(f"Вопрос: {instr}\nОтвет: {out}")
        if len(pairs) >= MAX_EXAMPLES:
            break
    return pairs


def generate_answer(lib, tokenizer, assemblies, prompt: str, max_words: int = 35):
    lib.reset_state()
    prompt_ids = tokenizer.encode(prompt)
    for wid in prompt_ids:
        if wid == 0:
            continue
        arr = assemblies[wid]
        lib.apply_word(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), ASSEMBLY_SIZE, 0, 0)

    scores = np.zeros(tokenizer.vocab_size, dtype=np.float32)
    assemblies_ptr = assemblies.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
    scores_ptr = scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    generated = []
    recent = []
    for _ in range(max_words):
        lib.score_words(assemblies_ptr, tokenizer.vocab_size, ASSEMBLY_SIZE, scores_ptr)
        scores[0] = -1e9  # запрет <UNK>
        # Короткая адаптация ансамблей против зацикливания одного слова
        for r_id in recent[-4:]:
            scores[r_id] -= 0.45

        # Выбираем самый возбуждённый синапсами ансамбль слова (топ-3 с температурой)
        top_idx = np.argpartition(scores, -3)[-3:]
        top_vals = scores[top_idx]
        probs = np.exp((top_vals - top_vals.max()) / 0.12)
        probs /= probs.sum()
        next_id = int(np.random.choice(top_idx, p=probs))

        tok = tokenizer.itos[next_id]
        if "\n\n" in tok or tok.strip() == "Вопрос":
            break

        generated.append(tok)
        recent.append(next_id)
        arr = assemblies[next_id]
        lib.apply_word(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), ASSEMBLY_SIZE, 0, 0)

    return "".join(generated).strip()


def main():
    pairs = download_pairs()
    full_text = "\n\n".join(pairs) + "\n"
    tokenizer = WordTokenizer(full_text)
    encoded_pairs = [tokenizer.encode(p) for p in pairs]

    # Кодируем каждое слово ансамблем из 400 нейронов в сенсорно-речевой коре
    rng = np.random.default_rng(42)
    assemblies = rng.integers(0, SENSORY_POOL, size=(tokenizer.vocab_size, ASSEMBLY_SIZE), dtype=np.uint32)

    # Проверяем доступную ОЗУ, чтобы 1 млрд синапсов (~4.7 GiB) точно влез
    avail_ram = get_available_ram_bytes()
    needed_for_1b = N_NEURONS * TARGET_SYNAPSES_PER_NEURON * 5  # 4 байта target + 1 байт weight
    if avail_ram >= needed_for_1b + 900 * 1024**2:
        k_syn = TARGET_SYNAPSES_PER_NEURON
    else:
        k_syn = max(200, int((avail_ram - 900 * 1024**2) // (N_NEURONS * 5)))
        print(f"[Память] Доступно {avail_ram / 1024**3:.2f} GiB -> масштабирую до {k_syn} синапсов/нейрон.")

    total_synapses = N_NEURONS * k_syn
    lib = compile_cpp_brain()

    t0 = time.time()
    print(f"[Инициализация] Создаю {N_NEURONS:,} нейронов и {total_synapses:,} синапсов...")
    if lib.init_brain(N_NEURONS, k_syn, 1337) != 0:
        raise MemoryError("Не хватило оперативной памяти для выделения синапсов.")
    print(f"[Готово] Мозг создан за {time.time() - t0:.2f}с.")

    print(f"[STDP-обучение] Прогоняю {len(encoded_pairs)} диалогов ({EPOCHS} эпохи) без backprop...")
    train_start = time.time()
    for epoch in range(1, EPOCHS + 1):
        for seq in encoded_pairs:
            lib.reset_state()
            for wid in seq:
                if wid == 0:
                    continue
                arr = assemblies[wid]
                lib.apply_word(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), ASSEMBLY_SIZE, 1, 14)

        print(
            f"Эпоха {epoch}/{EPOCHS} | "
            f"Всего спайков: {lib.get_total_spikes():,} | "
            f"Синапсов усилено STDP: {lib.get_stdp_updates():,} | "
            f"Время: {time.time() - train_start:.1f}с"
        )

    print("\n=========== АССОЦИАТИВНЫЙ ВСПОМИНАТЕЛЬНЫЙ ТЕСТ ===========")
    for q in TEST_QUESTIONS:
        ans = generate_answer(lib, tokenizer, assemblies, f"Вопрос: {q}\nОтвет:")
        print(f"Вопрос: {q}")
        print(f"Ответ:  {ans}\n")
    print("==========================================================")

    lib.free_brain()


if __name__ == "__main__":
    main()
