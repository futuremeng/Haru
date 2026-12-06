// A small C ABI over llama.cpp for Haru: embeddings in, hidden states out.
//
// The language model runs in llama.cpp with its routed experts in host memory
// (mmap), except those of the first gpu_expert_layers layers, and everything
// else on the GPU. Haru adds up its three input streams
// itself, so a position enters as an embedding; what comes back is the hidden
// state after the final norm, from which Haru computes the text logits and the
// audio latent. One conversation (one llama.cpp sequence) at a time.
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"

#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

thread_local std::string last_error;

struct Engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    int n_embd = 0;
    int n_batch = 0;

    ~Engine() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
};

}  // namespace

extern "C" {

const char * haru_llama_error(void) { return last_error.c_str(); }

// threads: CPU threads for the experts. context: positions of one conversation.
// batch: largest number of positions in one forward call.
// gpu_expert_layers: layers, from the first, whose routed experts go to the GPU.
void * haru_llama_open(const char * path, int threads, int context, int batch, int gpu_expert_layers) {
    auto * engine = new Engine;
    try {
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        // Routed experts (most of the weights) stay in host memory, except
        // those of layers 0 .. gpu_expert_layers-1. The token embedding and the
        // LM head are never used: positions arrive as embeddings, and with
        // hidden_states_only.patch the graph ends at the final norm. Left in
        // the mmap, they are not even read.
        // Local change: spread the GPU expert layers evenly over all layers
        // instead of taking the first ones, so that llama.cpp's contiguous
        // per-GPU layer ranges stay balanced when several GPUs are visible.
        std::string experts = "^blk\\.";
        if (gpu_expert_layers > 0) {
            const int total_layers = 49;  // blk.0 .. blk.48 in Haru-122B-A10B
            const int n = std::min(gpu_expert_layers, total_layers);
            experts += "(?!(";
            for (int i = 0; i < n; ++i) {
                if (i)
                    experts += "|";
                experts += std::to_string(static_cast<int>(static_cast<long long>(i) * total_layers / n));
            }
            experts += ")\\.)";
        }
        experts += "[0-9]+\\.ffn_(up|down|gate|gate_up)_exps";
        const llama_model_tensor_buft_override overrides[] = {
            {experts.c_str(), ggml_backend_cpu_buffer_type()},
            {"^token_embd\\.", ggml_backend_cpu_buffer_type()},
            {"^output\\.weight$", ggml_backend_cpu_buffer_type()},
            {nullptr, nullptr},
        };
        mp.tensor_buft_overrides = overrides;
        mp.n_gpu_layers = 999;
        engine->model = llama_model_load_from_file(path, mp);
        if (!engine->model) throw std::runtime_error(std::string("could not load ") + path);
        engine->n_embd = llama_model_n_embd(engine->model);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = context;
        cp.n_batch = cp.n_ubatch = batch;
        cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.embeddings = true;  // return the hidden states (and, patched, nothing else)
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = GGML_TYPE_BF16;
        engine->ctx = llama_init_from_model(engine->model, cp);
        if (!engine->ctx) throw std::runtime_error("could not create the llama.cpp context");
        engine->n_batch = batch;
        return engine;
    } catch (const std::exception & e) {
        last_error = e.what();
        delete engine;
        return nullptr;
    }
}

void haru_llama_close(void * handle) { delete static_cast<Engine *>(handle); }

int haru_llama_n_embd(void * handle) { return static_cast<Engine *>(handle)->n_embd; }

// Forget the conversation: attention cache and recurrent state.
void haru_llama_reset(void * handle) {
    llama_memory_clear(llama_get_memory(static_cast<Engine *>(handle)->ctx), true);
}

// Run n positions starting at position start: x [n, n_embd] -> out [n, n_embd], float32.
int haru_llama_forward(void * handle, const float * x, int n, int start, float * out) {
    try {
        auto * engine = static_cast<Engine *>(handle);
        if (n < 1 || n > engine->n_batch) throw std::runtime_error("batch of " + std::to_string(n) + " positions");
        // Text positions: the same index on every rotary axis.
        const int axes = 4;
        std::vector<llama_pos> pos(size_t(axes) * n);
        for (int axis = 0; axis < axes; ++axis)
            for (int i = 0; i < n; ++i) pos[size_t(axis) * n + i] = start + i;
        std::vector<int32_t> n_seq(n, 1);
        llama_seq_id seq = 0;
        std::vector<llama_seq_id *> seq_ids(n, &seq);
        std::vector<int8_t> outputs(n, 1);

        llama_batch batch{};
        batch.n_tokens = n;
        batch.embd = const_cast<float *>(x);
        batch.pos = pos.data();
        batch.n_seq_id = n_seq.data();
        batch.seq_id = seq_ids.data();
        batch.logits = outputs.data();
        const int rc = llama_decode(engine->ctx, batch);
        if (rc != 0) throw std::runtime_error("llama_decode returned " + std::to_string(rc));
        for (int i = 0; i < n; ++i) {
            const float * row = llama_get_embeddings_ith(engine->ctx, i);
            if (!row) throw std::runtime_error("no hidden state for position " + std::to_string(i));
            std::memcpy(out + size_t(i) * engine->n_embd, row, sizeof(float) * engine->n_embd);
        }
        return 0;
    } catch (const std::exception & e) {
        last_error = e.what();
        return 1;
    }
}

}  // extern "C"
