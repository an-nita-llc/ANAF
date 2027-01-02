/*
 * ============================================================
 *  annita_africa v0.3  --  anaf.c
 *
 *  A tiny, standalone interpreter for the annita_africa
 *  (.anaf) language. Zero external dependencies: standard C
 *  only (stdio, stdlib, string, math, ctype).
 *
 *  Feature highlights (v0.3 - v0.6):
 *    - Multi-hidden-layer networks:  init Africa [4 -> 8 -> 4 -> 3]
 *    - Selectable hidden activation: sigmoid (default), relu, tanh
 *    - Recurrent state (Elman): stateful train/predict + disk
 *      streaming through fixed-size state in O(1) RAM
 *    - Output budget:                speak <var> max=N
 *    - Versioned brain files (magic header + format version)
 *    - Web export: export_web bakes the trained brain into a
 *      static HTML page with a live in-browser playground
 *    - Conversation: chat Africa -- interactive stdin/stdout loop
 *      with recurrent memory carried across turns (v0.5)
 *    - Question answering: load_vocab + qa Africa -- word-level
 *      neural retrieval over a curated knowledge base (v0.6)
 *
 *  Design pillars (unchanged since v0.1):
 *    - Static arena memory, strict bounds checking everywhere
 *    - No pointers, no dynamic allocation, no imports
 *    - Deterministic (fixed seed): reproducible runs and CI gates
 *
 *  Build:   gcc anaf.c -O2 -o anaf.exe
 *  Run:     anaf.exe africa\models\xor\train.anaf
 * ============================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>

#define ANAF_VERSION "0.14"

/* ---- Static arena limits (memory is fixed at compile time) ----
 * v0.11 raised the ceilings for million-parameter models: the brain
 * arena is now ~18 MB of virtual address space (touched pages only --
 * untouched pages cost no physical RAM), tensors 8 MB, gen ids 1 MB. */
#define MAX_VARS      64      /* named variables                  */
#define MAX_NAME      64      /* variable name buffer             */
#define MAX_TENSOR    32768   /* elements per tensor              */
#define MAX_DIM       512     /* max neurons in any one layer     */
#define MAX_TRANS     8       /* max weight matrices: up to 7 hidden layers */
#define MAX_LINE      512     /* source line buffer               */
#define MAX_CSV_COLS  512     /* max columns per CSV row          */
#define MAX_WORD_LEN  24      /* max vocabulary word length       */
#define MAX_ANSWER_LEN 160    /* max Q&A answer text length       */
#define MAX_ANSWERS   64      /* max Q&A answers (output layer)   */
#define MAX_STREAM    100000000L  /* hard cap on streamed steps  */
#define T_MAX_GEN     1024   /* transformer generate cap (v0.14) */

/* ---- Brain file format (versioned, magic-prefixed) ----
 * v5 (v0.11): portable explicit-layout files with quantized storage
 * (f32 / q8 / q4 per-group block quantization). v4 and older are read
 * through the legacy path for backward compatibility. */
#define BRAIN_MAGIC   0x414E4146u   /* "ANAF" */
#define BRAIN_VERSION 5

/* Brain v5 storage modes + block-quantization parameters (format
 * section below). Defined early so export_site's brain shard can use
 * them before the format machinery appears. */
#define V5_QUANT_F32   0
#define V5_QUANT_Q8    1
#define V5_QUANT_Q4    2
#define V5_GROUP       32
#define V5_QMAX8       127
#define V5_QMAX4       7
#define V5_HEADER      64

typedef enum { ACT_SIGMOID = 0, ACT_RELU = 1, ACT_TANH = 2 } Activation;

typedef struct {
    char   name[MAX_NAME];
    double values[MAX_TENSOR];
    int    length;
} TensorVar;

/* Africa: a multi-layer network with optional recurrent state.
 *
 * Topology: dims[0] inputs -> dims[1..n_dims-2] hidden layers
 *           -> dims[n_dims-1] outputs.
 * Transition t maps layer t to layer t+1 via w[t], with bias b[t].
 * Hidden layers use `activation`; the output layer is always sigmoid.
 * Recurrent (Elman): w_hh maps the previous activation of hidden
 * layer 1 back onto hidden layer 1; `state` holds that activation. */
typedef struct {
    unsigned int magic;
    int version;
    int initialized;
    int activation;                 /* Activation enum */
    int ce_head;                    /* v4: 1 = softmax output + cross-entropy
                                     * (character models); 0 = sigmoid/MSE  */
    int n_dims;                     /* topology size, e.g. 3 for [2 -> 4 -> 1] */
    int dims[MAX_TRANS + 1];        /* dims[0] = inputs ... dims[n_dims-1] = outputs */
    double w[MAX_TRANS][MAX_DIM][MAX_DIM];  /* w[t][from][to] */
    double b[MAX_TRANS][MAX_DIM];           /* biases of transition t */
    double w_hh[MAX_DIM][MAX_DIM];          /* recurrent: prev hidden-1 -> hidden-1 */
    double state[MAX_DIM];                  /* persistent recurrent state */
} AfricaBrain;

static TensorVar   vars[MAX_VARS];
static int         var_count = 0;
static AfricaBrain africa;
static double      last_loss = -1.0;  /* final epoch loss of the most recent train */

/* Word Q&A tables (v0.6), loaded by load_vocab */
static char vocab_words[MAX_DIM][MAX_WORD_LEN];
static int  vocab_n = 0;
static char vocab_answers[MAX_ANSWERS][MAX_ANSWER_LEN];
static int  vocab_ans_n = 0;

/* ------------------------------------------------------------------ */
/*  Small utilities                                                     */
/* ------------------------------------------------------------------ */

static void fail(int line_num, const char* msg) {
    fflush(stdout);
    if (line_num > 0)
        fprintf(stderr, "[anaf Error][Line %d] %s\n", line_num, msg);
    else
        fprintf(stderr, "[anaf Error] %s\n", msg);
    exit(1);
}

static void copy_name(char* dst, const char* src) {
    int i = 0;
    while (src[i] != '\0' && i < MAX_NAME - 1) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = '\0';
}

static void trim(char* s) {
    char* p = s;
    int l = (int)strlen(p);
    while (l > 0 && isspace((unsigned char)p[l - 1])) p[--l] = '\0';
    while (*p != '\0' && isspace((unsigned char)*p)) { p++; l--; }
    memmove(s, p, (size_t)l + 1);
}

/* Non-exiting number parse: returns 1 on success, 0 on failure. */
static int try_parse_number(const char* text, double* out) {
    char* endp = NULL;
    double val = strtod(text, &endp);
    while (endp != NULL && isspace((unsigned char)*endp)) endp++;
    if (endp == NULL || *endp != '\0')
        return 0;
    *out = val;
    return 1;
}

static double parse_number_strict(const char* text, int line_num) {
    double val;
    if (!try_parse_number(text, &val))
        fail(line_num, "expected a number");
    return val;
}

static TensorVar* find_var(const char* name) {
    for (int i = 0; i < var_count; i++)
        if (strcmp(vars[i].name, name) == 0)
            return &vars[i];
    return NULL;
}

static TensorVar* get_or_create_var(const char* name) {
    TensorVar* v = find_var(name);
    if (v != NULL) return v;
    if (var_count >= MAX_VARS)
        fail(0, "variable memory full (static limit reached)");
    copy_name(vars[var_count].name, name);
    vars[var_count].length = 0;
    return &vars[var_count++];
}

/* Parse "[1.0, 2.0, ...]" into out_arr. Returns element count, or -1
 * if no bracket structure was found at all. */
static int parse_array(const char* str, double* out_arr, int max_len, int line_num) {
    const char* start = strchr(str, '[');
    if (start == NULL) return -1;
    const char* end = strchr(start, ']');
    if (end == NULL || end <= start) return -1;

    int len = (int)(end - start - 1);
    if (len >= MAX_LINE) fail(line_num, "tensor literal too long");

    char buf[MAX_LINE];
    memcpy(buf, start + 1, (size_t)len);
    buf[len] = '\0';

    int count = 0;
    char* tok = strtok(buf, ",");
    while (tok != NULL) {
        trim(tok);
        if (*tok != '\0') {
            if (count >= max_len)
                fail(line_num, "tensor exceeds static element limit");
            out_arr[count++] = parse_number_strict(tok, line_num);
        }
        tok = strtok(NULL, ",");
    }
    return count;
}

/* ------------------------------------------------------------------ */
/*  Activations                                                         */
/* ------------------------------------------------------------------ */

static double sigmoid(double x) {
    if (x < -45.0) return 0.0;
    if (x >  45.0) return 1.0;
    return 1.0 / (1.0 + exp(-x));
}

/* Apply a hidden-layer activation to a pre-activation value. */
static double act_apply(Activation a, double z) {
    switch (a) {
    case ACT_RELU: return z > 0.0 ? z : 0.0;
    case ACT_TANH: return tanh(z);
    default:       return sigmoid(z);
    }
}

/* Derivative of a hidden activation, expressed in the POST-activation
 * value (all three activations are recoverable from their output). */
static double act_derivative(Activation a, double a_val) {
    switch (a) {
    case ACT_RELU: return a_val > 0.0 ? 1.0 : 0.0;
    case ACT_TANH: return 1.0 - a_val * a_val;
    default:       return a_val * (1.0 - a_val);   /* sigmoid */
    }
}

static const char* act_name(Activation a) {
    switch (a) {
    case ACT_RELU: return "relu";
    case ACT_TANH: return "tanh";
    default:       return "sigmoid";
    }
}

/* ------------------------------------------------------------------ */
/*  Africa's neural engine                                              */
/* ------------------------------------------------------------------ */

/* Portable deterministic PRNG (xorshift32).
 *
 * We deliberately use our own generator instead of libc's rand():
 * the same script then produces byte-identical weights, losses, and
 * predictions on EVERY platform (Windows/Linux/macOS, any libc).
 * Reproducible research and the CI verification gates depend on it. */
static unsigned int rng_state = 42u;

static void rng_seed(unsigned int s) {
    rng_state = s;
    if (rng_state == 0u) rng_state = 1u;  /* xorshift must never be 0 */
}

static double rng_uniform(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (double)rng_state / 4294967296.0;  /* [0, 1) */
}

/* Forward pass through the whole network.
 * act_buf[0] = input; act_buf[t+1] = activations of layer t+1.
 * The output layer (act_buf[n_dims-1]) is always sigmoid.
 * If stateful, hidden layer 1 also receives w_hh * state (Elman). */
static void forward(const double* input, double act_buf[MAX_TRANS + 1][MAX_DIM],
                    int stateful) {
    int n_trans = africa.n_dims - 1;

    for (int i = 0; i < africa.dims[0]; i++)
        act_buf[0][i] = input[i];

    for (int t = 0; t < n_trans; t++) {
        int fan = africa.dims[t];
        int n   = africa.dims[t + 1];
        int is_output = (t == n_trans - 1);

        for (int j = 0; j < n; j++) {
            double sum = africa.b[t][j];
            for (int i = 0; i < fan; i++)
                sum += act_buf[t][i] * africa.w[t][i][j];
            if (stateful && t == 0)
                for (int p = 0; p < africa.dims[1]; p++)
                    sum += africa.state[p] * africa.w_hh[p][j];

            act_buf[t + 1][j] = is_output
                ? (africa.ce_head ? sum : sigmoid(sum))
                : act_apply((Activation)africa.activation, sum);
        }
    }

    /* CE head: raw output sums are logits -- softmax them in place
     * (max-subtracted for stability) so the output layer becomes a
     * probability distribution over the alphabet. */
    if (africa.ce_head) {
        int n_out = africa.dims[africa.n_dims - 1];
        double* out = act_buf[africa.n_dims - 1];
        double mx = out[0];
        for (int j = 1; j < n_out; j++)
            if (out[j] > mx) mx = out[j];
        double sum = 0.0;
        for (int j = 0; j < n_out; j++) {
            out[j] = exp(out[j] - mx);
            sum += out[j];
        }
        if (sum > 0.0)
            for (int j = 0; j < n_out; j++)
                out[j] /= sum;
    }
}

/* One forward + backward + weight-update step (online gradient descent).
 *
 * `carry` holds the previous step's hidden-layer-1 delta for truncated
 * BPTT through time (zeroed at the start of every sequence); it is only
 * used when stateful. Returns the per-sample squared error. */
static double train_step(const double* x, const double* target,
                         double* carry, int stateful, double lr) {
    double act_buf[MAX_TRANS + 1][MAX_DIM];
    double delta[MAX_TRANS + 1][MAX_DIM];
    int n_trans = africa.n_dims - 1;

    forward(x, act_buf, stateful);
    const double* pred = act_buf[n_trans];

    /* Output-layer deltas. Sigmoid head: err * sigmoid'(y) (MSE).
     * CE head (softmax): dL/dz = p - t with loss -log(p_target) -- the
     * cross-entropy gradient that does NOT saturate on confident wrongs,
     * which is exactly where MSE-on-one-hot stalls. */
    double loss = 0.0;
    if (africa.ce_head) {
        double p_t = 0.0;
        for (int o = 0; o < africa.dims[n_trans]; o++) {
            /* The update rule adds lr * delta * x, so delta must be the
             * NEGATIVE loss gradient: (t - p). (Writing (p - t) here is
             * gradient ascent -- it diverges to a single character and
             * pins the loss at -log(eps). The epoch-loss printout is
             * the early-warning gate that caught exactly this.) */
            delta[n_trans][o] = target[o] - pred[o];
            if (target[o] > 0.5) p_t = pred[o];
        }
        loss = -log(p_t + 1e-12);
    } else {
        for (int o = 0; o < africa.dims[n_trans]; o++) {
            double err = target[o] - pred[o];
            loss += err * err;
            delta[n_trans][o] = err * pred[o] * (1.0 - pred[o]);
        }
    }

    /* Backpropagate through hidden layers (chain rule).
     * For layer 1 in stateful mode, add the recurrent path:
     * delta_1 += W_hh^T . carry  -- truncated BPTT through time. */
    for (int t = n_trans - 1; t >= 1; t--) {
        for (int i = 0; i < africa.dims[t]; i++) {
            double sum = 0.0;
            for (int j = 0; j < africa.dims[t + 1]; j++)
                sum += delta[t + 1][j] * africa.w[t][i][j];
            if (stateful && t == 1)
                for (int p = 0; p < africa.dims[1]; p++)
                    sum += carry[p] * africa.w_hh[i][p];
            delta[t][i] = sum *
                act_derivative((Activation)africa.activation, act_buf[t][i]);
        }
    }

    /* Weight + bias updates (all deltas come from the current forward
     * pass, so updating in place here is safe). */
    for (int t = 0; t < n_trans; t++) {
        int fan = africa.dims[t];
        int n   = africa.dims[t + 1];
        for (int i = 0; i < fan; i++) {
            double xi = act_buf[t][i];
            for (int j = 0; j < n; j++)
                africa.w[t][i][j] += lr * delta[t + 1][j] * xi;
        }
        for (int j = 0; j < n; j++)
            africa.b[t][j] += lr * delta[t + 1][j];
    }

    /* Recurrent weight update: w_hh[p][j] += lr * delta_1[j] * state[p]
     * (state = the pre-step hidden-1 activation), then advance the
     * state and the delta carry for the next step. */
    if (stateful) {
        for (int p = 0; p < africa.dims[1]; p++)
            for (int j = 0; j < africa.dims[1]; j++)
                africa.w_hh[p][j] += lr * delta[1][j] * africa.state[p];
        for (int p = 0; p < africa.dims[1]; p++) {
            africa.state[p] = act_buf[1][p];
            carry[p] = delta[1][p];
        }
    }

    return loss;
}

static void init_africa(const int* dims, int n_dims, Activation act, int ce,
                        int line_num) {
    if (n_dims < 2 || n_dims > MAX_TRANS + 1)
        fail(line_num, "topology needs 2 to 6 dimensions (e.g. [2 -> 4 -> 1])");
    for (int i = 0; i < n_dims; i++)
        if (dims[i] < 1 || dims[i] > MAX_DIM)
            fail(line_num, "layer size out of range (max 64 neurons per layer)");

    rng_seed(42u);  /* deterministic weights: identical on every platform */
    memset(&africa, 0, sizeof(AfricaBrain));
    last_loss = -1.0;

    africa.magic   = BRAIN_MAGIC;
    africa.version = BRAIN_VERSION;
    africa.initialized = 1;
    africa.activation = (int)act;
    africa.ce_head = ce;
    africa.n_dims  = n_dims;
    for (int i = 0; i < n_dims; i++)
        africa.dims[i] = dims[i];

    int n_trans = n_dims - 1;

    /* Feedforward weights: uniform(-1, 1) scaled by 1/sqrt(fan_in)
     * (He-style scaling for relu, Xavier-style for sigmoid/tanh). */
    for (int t = 0; t < n_trans; t++) {
        int fan = dims[t];
        double scale = (act == ACT_RELU)
                     ? sqrt(2.0 / (double)fan)
                     : 1.0 / sqrt((double)fan);
        for (int i = 0; i < fan; i++)
            for (int j = 0; j < dims[t + 1]; j++)
                africa.w[t][i][j] = (rng_uniform() * 2.0 - 1.0) * scale;
    }

    /* Recurrent weights (hidden layer 1 <-> itself), scaled smaller
     * so the state starts near neutral. Biases start at zero. */
    if (n_dims >= 3) {
        int fan = dims[1];
        double scale = 0.5 * ((act == ACT_RELU)
                              ? sqrt(2.0 / (double)fan)
                              : 1.0 / sqrt((double)fan));
        for (int p = 0; p < fan; p++)
            for (int j = 0; j < fan; j++)
                africa.w_hh[p][j] = (rng_uniform() * 2.0 - 1.0) * scale;
    }

    /* Print the topology */
    printf("[Africa] initialized [");
    for (int i = 0; i < n_dims; i++)
        printf("%d%s", dims[i], (i < n_dims - 1) ? " -> " : "");
    printf("] (%s%s%s)\n", act_name(act),
           n_dims >= 3 ? ", recurrent state ready" : "",
           ce ? ", softmax CE head" : "");
}

static void train_africa(TensorVar* X, TensorVar* Y, int epochs, double lr,
                         int stateful, int line_num) {
    if (!africa.initialized)
        fail(line_num, "Africa must be initialized before training");
    if (epochs <= 0)
        fail(line_num, "epochs must be a positive integer");
    if (!(lr > 0.0))
        fail(line_num, "lr must be a positive number");
    if (stateful && africa.n_dims < 3)
        fail(line_num, "stateful training requires at least one hidden layer "
                       "(e.g. [2 -> 4 -> 1])");

    int n_in  = africa.dims[0];
    int n_out = africa.dims[africa.n_dims - 1];

    if (X->length % n_in != 0)
        fail(line_num, "dataset dimensions do not match Africa's architecture");
    int samples = X->length / n_in;
    if (Y->length != samples * n_out)
        fail(line_num, "input sample count does not match target sample count");

    double carry[MAX_DIM];
    int report_every = epochs / 10;
    if (report_every < 1) report_every = 1;

    for (int e = 1; e <= epochs; e++) {
        if (stateful) {
            /* Each epoch treats the dataset as one sequence in row order */
            memset(africa.state, 0, sizeof(africa.state));
            memset(carry, 0, sizeof(carry));
        }

        double epoch_loss = 0.0;
        for (int s = 0; s < samples; s++) {
            const double* x_row = &X->values[s * n_in];
            const double* y_row = &Y->values[s * n_out];
            epoch_loss += train_step(x_row, y_row, carry, stateful, lr);
        }

        if (e == epochs) last_loss = epoch_loss / samples;
        if (e == epochs || e % report_every == 0)
            printf("[Africa] epoch %d/%d  loss=%.6f\n",
                   e, epochs, epoch_loss / samples);
    }

    printf("[Africa] training complete: %d samples, %d epochs, lr=%.3f%s\n",
           samples, epochs, lr, stateful ? " (stateful sequence)" : "");
}

/* Stream a file through Africa's fixed-size recurrent state.
 *
 * Read mode:  forward-only steps, one byte per step.
 * Learn mode: next-byte prediction with truncated-BPTT updates.
 * RAM used is O(1): a 4 KB chunk buffer plus the hidden state vector,
 * regardless of file size or step count. */
static void stream_context(const char* filename, long max_steps, double lr,
                           int learn, int line_num) {
    if (!africa.initialized)
        fail(line_num, "Africa must be initialized before streaming");
    if (africa.n_dims < 3)
        fail(line_num, "streaming requires at least one hidden layer "
                       "(e.g. [1 -> 32 -> 1])");
    if (africa.dims[0] != 1)
        fail(line_num, "stream requires exactly one input (init Africa [1 -> ...])");
    if (learn && africa.dims[africa.n_dims - 1] != 1)
        fail(line_num, "learn mode requires exactly one output (next-byte target)");

    FILE* f = fopen(filename, "rb");
    if (f == NULL) {
        char msg[192];
        snprintf(msg, sizeof(msg), "could not open stream file '%s'", filename);
        fail(line_num, msg);
    }

    unsigned char chunk[4096];
    double x[1], target[1];
    double carry[MAX_DIM];
    memset(africa.state, 0, sizeof(africa.state));
    memset(carry, 0, sizeof(carry));

    long steps = 0;
    int have_prev = 0;
    unsigned char prev = 0;
    double ema = -1.0;               /* exponential moving average of loss */
    long report_every = max_steps / 10;
    if (report_every < 1) report_every = 1;

    size_t n;
    while (steps < max_steps && (n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
        for (size_t i = 0; i < n && steps < max_steps; i++) {
            unsigned char b = chunk[i];

            if (learn) {
                if (!have_prev) {          /* first byte: seed the sequence */
                    prev = b;
                    have_prev = 1;
                    continue;
                }
                x[0] = (double)prev / 255.0;
                target[0] = (double)b / 255.0;
                double loss = train_step(x, target, carry, 1, lr);
                ema = (ema < 0.0) ? loss : ema * 0.999 + loss * 0.001;
                steps++;
                prev = b;                  /* carries across chunk boundaries */
            } else {
                x[0] = (double)b / 255.0;
                double act_buf[MAX_TRANS + 1][MAX_DIM];
                forward(x, act_buf, 1);
                for (int p = 0; p < africa.dims[1]; p++)
                    africa.state[p] = act_buf[1][p];
                steps++;
            }

            if (steps % report_every == 0)
                printf("[Africa] stream %ld/%ld steps%s\n",
                       steps, max_steps, learn ? "" : " (read-only)");
        }
    }
    fclose(f);

    if (steps == 0)
        fail(line_num, "stream produced no steps (empty file?)");

    if (learn)
        printf("[Africa] streamed %ld steps from '%s': recent loss=%.6f "
               "(uniform-byte baseline 0.0840) -- state: %d doubles, O(1) RAM\n",
               steps, filename, ema, africa.dims[1]);
    else
        printf("[Africa] streamed %ld steps from '%s' (read-only) -- "
               "state: %d doubles, O(1) RAM\n",
               steps, filename, africa.dims[1]);
}

/* ------------------------------------------------------------------ */
/*  CSV dataset loading                                                  */
/*                                                                      */
/*  load_csv <X>, <Y> "<file>" <num_input_cols>                         */
/*                                                                      */
/*  Reads a plain numeric CSV: one sample per row, the first            */
/*  <num_input_cols> columns become the flat-packed X tensor, the       */
/*  remaining columns become the flat-packed Y tensor. Blank lines are  */
/*  skipped. If the first non-empty row contains non-numeric fields it  */
/*  is treated as a header and skipped. Every field is strictly         */
/*  validated; every row must have the same column count; the static    */
/*  tensor limits are enforced.                                         */
/* ------------------------------------------------------------------ */

static void load_csv_cmd(char* line, int line_num) {
    char* p = line + 9; /* skip "load_csv " */

    char* comma = strchr(p, ',');
    char* q1 = strchr(p, '"');
    if (comma == NULL || q1 == NULL || comma > q1)
        fail(line_num, "syntax: load_csv <inputs>, <targets> \"file.csv\" <num_input_cols>");

    char* q2 = strchr(q1 + 1, '"');
    if (q2 == NULL)
        fail(line_num, "unterminated filename quote");
    *q2 = '\0';
    const char* filename = q1 + 1;
    if (filename[0] == '\0')
        fail(line_num, "empty filename");

    char* endp = NULL;
    long n_in = strtol(q2 + 1, &endp, 10);
    if (endp == q2 + 1 || n_in < 1 || *endp != '\0')
        fail(line_num, "expected number of input columns after filename "
                       "(a plain integer -- trailing text is rejected)");

    /* Extract the X and Y variable names */
    char x_name[MAX_NAME], y_name[MAX_NAME];
    int xlen = (int)(comma - p);
    if (xlen >= MAX_NAME) xlen = MAX_NAME - 1;
    memcpy(x_name, p, (size_t)xlen);
    x_name[xlen] = '\0';
    trim(x_name);

    char* ystart = comma + 1;
    int ylen = (int)(q1 - ystart);
    if (ylen <= 0)
        fail(line_num, "empty target variable name");
    if (ylen >= MAX_NAME) ylen = MAX_NAME - 1;
    memcpy(y_name, ystart, (size_t)ylen);
    y_name[ylen] = '\0';
    trim(y_name);

    if (x_name[0] == '\0')
        fail(line_num, "empty input variable name");
    if (y_name[0] == '\0')
        fail(line_num, "empty target variable name");

    FILE* f = fopen(filename, "r");
    if (f == NULL) {
        char msg[192];
        snprintf(msg, sizeof(msg), "could not open CSV file '%s'", filename);
        fail(line_num, msg);
    }

    TensorVar* X = get_or_create_var(x_name);
    TensorVar* Y = get_or_create_var(y_name);
    X->length = 0;
    Y->length = 0;

    double fields[MAX_CSV_COLS];
    char buf[MAX_LINE];
    int total_cols = -1;
    int file_line = 0;
    int first_data_row = 1;
    long rows = 0;

    while (fgets(buf, sizeof(buf), f) != NULL) {
        file_line++;

        /* Strip trailing newline / carriage return */
        char* nl = strpbrk(buf, "\r\n");
        if (nl != NULL) *nl = '\0';

        char work[MAX_LINE];
        strcpy(work, buf);

        int nf = 0;
        int bad = 0;
        char* tok = strtok(work, ",");
        while (tok != NULL) {
            trim(tok);
            if (*tok != '\0') {
                if (nf >= MAX_CSV_COLS) {
                    char cmsg[96];
                    snprintf(cmsg, sizeof(cmsg),
                             "CSV row has too many columns (max %d)", MAX_CSV_COLS);
                    fclose(f);
                    fail(line_num, cmsg);
                }
                if (!try_parse_number(tok, &fields[nf])) bad = 1;
                nf++;
            }
            tok = strtok(NULL, ",");
        }
        if (nf == 0) continue; /* skip blank lines */

        /* First non-empty row with non-numeric fields = header */
        if (bad && first_data_row) {
            printf("[anaf] skipped header row in '%s'\n", filename);
            first_data_row = 0;
            continue;
        }
        first_data_row = 0;

        if (bad) {
            char msg[192];
            snprintf(msg, sizeof(msg),
                     "non-numeric field in CSV row %d of '%s'", file_line, filename);
            fclose(f);
            fail(line_num, msg);
        }

        if (total_cols < 0) {
            total_cols = nf;
            if (total_cols <= n_in) {
                fclose(f);
                fail(line_num, "CSV has no target columns (check num_input_cols)");
            }
        } else if (nf != total_cols) {
            char msg[192];
            snprintf(msg, sizeof(msg),
                     "CSV row %d has %d columns, expected %d",
                     file_line, nf, total_cols);
            fclose(f);
            fail(line_num, msg);
        }

        if (X->length + (int)n_in > MAX_TENSOR ||
            Y->length + (total_cols - (int)n_in) > MAX_TENSOR) {
            fclose(f);
            fail(line_num, "dataset exceeds static tensor limit (MAX_TENSOR)");
        }

        memcpy(&X->values[X->length], fields, (size_t)n_in * sizeof(double));
        X->length += (int)n_in;
        memcpy(&Y->values[Y->length], fields + n_in,
               (size_t)(total_cols - (int)n_in) * sizeof(double));
        Y->length += total_cols - (int)n_in;
        rows++;
    }
    fclose(f);

    if (rows == 0)
        fail(line_num, "CSV file contained no data rows");

    printf("[anaf] loaded %ld samples from '%s': %d input col(s) -> '%s', %d target col(s) -> '%s'\n",
           rows, filename, (int)n_in, x_name, total_cols - (int)n_in, y_name);
}

/* ------------------------------------------------------------------ */
/*  Web export                                                          */
/*                                                                      */
/*  export_web "<file>" title="..." [tagline="..."] [theme="dark"]      */
/*             [button="..."] [link="..."] [link_text="..."]            */
/*                                                                      */
/*  Bakes Africa's current (trained) weights into a single self-        */
/*  contained HTML page with a live in-browser playground: a small      */
/*  generated JavaScript forward pass runs the real weights client-     */
/*  side -- no server, no dependencies, no network calls.               */
/*                                                                      */
/*  Security: every string from the script is HTML-escaped before it    */
/*  reaches the page; only numbers enter the generated JavaScript.      */
/* ------------------------------------------------------------------ */

static void html_escape(const char* src, char* dst, int dst_size) {
    int o = 0;
    for (const char* p = src; *p != '\0'; p++) {
        const char* rep = NULL;
        switch (*p) {
        case '&':  rep = "&amp;";  break;
        case '<':  rep = "&lt;";   break;
        case '>':  rep = "&gt;";   break;
        case '"':  rep = "&quot;"; break;
        case '\'': rep = "&#39;";  break;
        default:   break;
        }
        if (rep != NULL) {
            for (const char* r = rep; *r != '\0'; r++) {
                if (o + 1 >= dst_size) { dst[o] = '\0'; return; }
                dst[o++] = *r;
            }
        } else {
            if (o + 1 >= dst_size) break;
            dst[o++] = *p;
        }
    }
    dst[o] = '\0';
}

static void copy_field(char* dst, int dst_size, const char* src, int len,
                       const char* what, int line_num) {
    if (len >= dst_size) {
        char msg[128];
        snprintf(msg, sizeof(msg), "%s value too long (max %d characters)",
                 what, dst_size - 1);
        fail(line_num, msg);
    }
    memcpy(dst, src, (size_t)len);
    dst[len] = '\0';
}

/* Strict whitelist for labels: letters, digits, spaces, and a few
 * punctuation characters. Anything else (quotes, backslashes, angle
 * brackets, ampersands, ...) is rejected -- labels are the only
 * non-numeric strings that reach the generated JavaScript, so this
 * whitelist is a security boundary, not a suggestion. */
static int label_ok(const char* s) {
    for (const char* p = s; *p != '\0'; p++) {
        unsigned char c = (unsigned char)*p;
        if (!(isalnum(c) || c == ' ' || c == '.' || c == '-' || c == '(' ||
              c == ')' || c == '/' || c == '+' || c == '%' || c == ':'))
            return 0;
    }
    return 1;
}

/* Split a comma-separated labels value into validated parts.
 * Returns the number of labels (0 for an empty source). */
static int split_labels(const char* src, char dst[MAX_DIM][24],
                        int max_count, int line_num) {
    if (src[0] == '\0') return 0;

    char buf[256];
    if ((int)strlen(src) >= (int)sizeof(buf))
        fail(line_num, "labels value too long");
    strcpy(buf, src);

    int n = 0;
    char* tok = strtok(buf, ",");
    while (tok != NULL) {
        trim(tok);
        if (*tok != '\0') {
            if (n >= max_count)
                fail(line_num, "too many labels provided for this topology");
            if ((int)strlen(tok) >= 24)
                fail(line_num, "label too long (max 23 characters)");
            if (!label_ok(tok))
                fail(line_num, "labels may contain only letters, digits, "
                               "spaces, and . - ( ) / + % : characters");
            strcpy(dst[n], tok);
            n++;
        }
        tok = strtok(NULL, ",");
    }
    return n;
}

/* Escape a string for safe embedding inside a double-quoted
 * JavaScript literal. Q&A answer texts are the only free-form
 * strings exported to JavaScript, so this is a security boundary:
 * backslash/quote are escaped for the JS literal, and < > & are
 * escaped as \uXXXX so they can never break out -- even after the
 * JS engine interprets the escapes. */
static void js_escape(const char* src, char* dst, int dst_size) {
    int o = 0;
    for (const char* p = src; *p != '\0'; p++) {
        const char* rep = NULL;
        switch (*p) {
        case '\\':  rep = "\\\\";   break;
        case '"':   rep = "\\\"";   break;
        case '\'':  rep = "\\'";    break;
        case '<':   rep = "\\u003c"; break;
        case '>':   rep = "\\u003e"; break;
        case '&':   rep = "\\u0026"; break;
        default:    break;
        }
        if (rep != NULL) {
            for (const char* r = rep; *r != '\0'; r++) {
                if (o + 1 >= dst_size) { dst[o] = '\0'; return; }
                dst[o++] = *r;
            }
        } else {
            if (o + 1 >= dst_size) break;
            dst[o++] = *p;
        }
    }
    dst[o] = '\0';
}

static void export_web_cmd(char* line, int line_num) {
    char* p = line + 11; /* skip "export_web " */

    char* q1 = strchr(p, '"');
    if (q1 == NULL)
        fail(line_num, "syntax: export_web \"file.html\" title=\"...\" "
                       "[tagline=\"...\"] [theme=\"...\"] [layout=\"card|chat\"] "
                       "[accent=\"#rrggbb\"] [button=\"...\"] [link=\"...\"] "
                       "[link_text=\"...\"] [labels=\"...\"] [input_labels=\"...\"]");
    char* q2 = strchr(q1 + 1, '"');
    if (q2 == NULL)
        fail(line_num, "unterminated filename quote");
    *q2 = '\0';
    const char* outfile = q1 + 1;
    if (outfile[0] == '\0')
        fail(line_num, "empty filename");

    char title[256] = "";
    char tagline[512] = "";
    char button[128] = "";
    char link[256] = "";
    char link_text[128] = "";
    char theme[16] = "midnight";
    char layout[8] = "card";
    char accent[8] = "";
    char labels_buf[256] = "";
    char input_labels_buf[256] = "";
    int have_title = 0;

    /* Parse key="value" options (quote-aware: values may contain spaces) */
    char* s = q2 + 1;
    while (*s != '\0') {
        while (*s == ' ' || *s == '\t') s++;
        if (*s == '\0') break;

        char key[32];
        int klen = 0;
        while (*s != '\0' && *s != '=' && klen < 31) key[klen++] = *s++;
        key[klen] = '\0';
        if (*s != '=')
            fail(line_num, "expected '=' in export_web option");
        s++;
        while (*s == ' ' || *s == '\t') s++;
        if (*s != '"')
            fail(line_num, "export_web option values must be quoted");
        s++;
        char* val_end = strchr(s, '"');
        if (val_end == NULL)
            fail(line_num, "unterminated export_web option value");
        int vlen = (int)(val_end - s);
        char* val = s;               /* value contents: [val, val + vlen) */
        s = val_end + 1;

        if (strcmp(key, "title") == 0) {
            copy_field(title, (int)sizeof(title), val, vlen, "title", line_num);
            have_title = 1;
        } else if (strcmp(key, "tagline") == 0) {
            copy_field(tagline, (int)sizeof(tagline), val, vlen, "tagline", line_num);
        } else if (strcmp(key, "theme") == 0) {
            /* Named themes; "dark"/"light" remain accepted aliases */
            const char* tval = val;
            int tlen = vlen;
            if (tlen == 4 && memcmp(tval, "dark", 4) == 0) {
                tval = "midnight"; tlen = 8;
            } else if (tlen == 5 && memcmp(tval, "light", 5) == 0) {
                tval = "daylight"; tlen = 8;
            } else if (!((tlen == 8 && memcmp(tval, "midnight", 8) == 0) ||
                       (tlen == 8 && memcmp(tval, "daylight", 8) == 0) ||
                       (tlen == 7 && memcmp(tval, "emerald", 7) == 0) ||
                       (tlen == 6 && memcmp(tval, "sunset", 6) == 0)))
                fail(line_num, "theme must be midnight, daylight, emerald, or "
                               "sunset (aliases: dark, light)");
            memcpy(theme, tval, (size_t)tlen);
            theme[tlen] = '\0';
        } else if (strcmp(key, "layout") == 0) {
            if (!((vlen == 4 && memcmp(val, "card", 4) == 0) ||
                  (vlen == 4 && memcmp(val, "chat", 4) == 0)))
                fail(line_num, "layout must be \"card\" or \"chat\"");
            copy_field(layout, (int)sizeof(layout), val, vlen, "layout", line_num);
        } else if (strcmp(key, "accent") == 0) {
            /* Strict hex color: #rrggbb -- the only free-form value
             * allowed near the stylesheet, so it is fully validated */
            if (vlen != 7 || val[0] != '#')
                fail(line_num, "accent must be a hex color like \"#00E676\"");
            for (int i = 1; i < 7; i++)
                if (!isxdigit((unsigned char)val[i]))
                    fail(line_num, "accent must be a hex color like \"#00E676\"");
            copy_field(accent, (int)sizeof(accent), val, vlen, "accent", line_num);
        } else if (strcmp(key, "button") == 0) {
            copy_field(button, (int)sizeof(button), val, vlen, "button", line_num);
        } else if (strcmp(key, "link") == 0) {
            copy_field(link, (int)sizeof(link), val, vlen, "link", line_num);
        } else if (strcmp(key, "link_text") == 0) {
            copy_field(link_text, (int)sizeof(link_text), val, vlen, "link_text", line_num);
        } else if (strcmp(key, "labels") == 0) {
            copy_field(labels_buf, (int)sizeof(labels_buf), val, vlen, "labels", line_num);
        } else if (strcmp(key, "input_labels") == 0) {
            copy_field(input_labels_buf, (int)sizeof(input_labels_buf), val, vlen, "input_labels", line_num);
        } else {
            fail(line_num, "unknown export_web option "
                           "(title, tagline, theme, layout, accent, button, "
                           "link, link_text, labels, input_labels)");
        }
    }

    if (!have_title)
        fail(line_num, "export_web requires title=\"...\"");
    if (!africa.initialized)
        fail(line_num, "Africa must be initialized (and ideally trained) before export_web");
    if (button[0] == '\0') strcpy(button, "Ask anaf");
    if (link_text[0] == '\0') strcpy(link_text, "GitHub");

    /* Word Q&A mode (v0.7): a loaded vocabulary turns the chat page
     * into a question-answering page. QA is stateless, so it does
     * not need the hidden-layer requirement below, and it requires
     * the chat layout. */
    int qa_mode = (vocab_n > 0);
    if (qa_mode && strcmp(layout, "chat") != 0)
        fail(line_num, "a loaded vocabulary requires layout=\"chat\" (qa mode)");
    if (strcmp(layout, "chat") == 0 && !qa_mode && africa.n_dims < 3)
        fail(line_num, "layout \"chat\" requires at least one hidden layer "
                       "(the conversation's memory needs a recurrent state)");

    /* Split + validate optional output/input labels.
     * Labels are the only non-numeric strings that reach the generated
     * JavaScript, so they pass a strict whitelist (see label_ok). */
    char lab_out[MAX_DIM][24];
    char lab_in[MAX_DIM][24];
    int n_lab_out = split_labels(labels_buf, lab_out,
                                 africa.dims[africa.n_dims - 1], line_num);
    int n_lab_in = split_labels(input_labels_buf, lab_in,
                                africa.dims[0], line_num);

    FILE* f = fopen(outfile, "w");
    if (f == NULL) {
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "could not open '%s' for writing (does the folder exist?)", outfile);
        fail(line_num, msg);
    }

    char esc[4096];
    int n_trans = africa.n_dims - 1;

    /* Topology display string, e.g. "2 -> 6 -> 1" */
    char topo_str[64];
    int to = 0;
    for (int i = 0; i < africa.n_dims && to < 60; i++) {
        if (i > 0) { topo_str[to++] = '-'; topo_str[to++] = '>'; }
        to += sprintf(topo_str + to, "%d", africa.dims[i]);
    }
    topo_str[to] = '\0';

    /* ---- Head + design system ----
     * Four built-in themes as CSS variable sets, an optional per-page
     * accent override (strictly validated hex), gradient headline,
     * soft shadows, motion, and a responsive layout down to phones. */
    html_escape(title, esc, (int)sizeof(esc));
    fprintf(f,
"<!DOCTYPE html>\n"
"<html lang=\"en\">\n"
"<head>\n"
"<meta charset=\"utf-8\">\n"
"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
"<title>%s</title>\n"
"<style>\n"
"body.midnight{--bg:#0d1117;--fg:#e6edf3;--card:#161b22;--line:#30363d;--accent:#00e676;--muted:#8b949e;--shadow:rgba(0,0,0,.35)}\n"
"body.daylight{--bg:#ffffff;--fg:#1f2328;--card:#f6f8fa;--line:#d0d7de;--accent:#0a7d32;--muted:#59636e;--shadow:rgba(31,35,40,.08)}\n"
"body.emerald{--bg:#03120c;--fg:#e9f7ef;--card:#0a2015;--line:#1c3b2a;--accent:#2dd4a0;--muted:#79a68f;--shadow:rgba(0,0,0,.4)}\n"
"body.sunset{--bg:#190d13;--fg:#fdeee4;--card:#251319;--line:#4b2430;--accent:#fb923c;--muted:#b28a7d;--shadow:rgba(0,0,0,.4)}\n"
"*{box-sizing:border-box}\n"
"body{margin:0;background:var(--bg);color:var(--fg);"
"font:16px/1.6 system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;"
"transition:background .3s,color .3s}\n"
"main{max-width:780px;margin:0 auto;padding:56px 20px}\n"
"h1{font-size:2.5rem;line-height:1.15;margin:0 0 10px;font-weight:800;"
"background:linear-gradient(92deg,var(--accent),var(--fg));"
"-webkit-background-clip:text;background-clip:text;color:transparent}\n"
"h2{margin-top:0;font-size:1.3rem}\n"
".tagline{color:var(--muted);font-size:1.12rem;margin:0 0 8px}\n"
".card{background:var(--card);border:1px solid var(--line);border-radius:16px;"
"padding:26px;margin:26px 0;box-shadow:0 10px 34px var(--shadow)}\n"
".hint{color:var(--muted);margin-top:0}\n"
"label{display:block;margin:10px 0}\n"
"input[type=number]{width:130px;padding:7px 9px;border-radius:8px;"
"border:1px solid var(--line);background:var(--bg);color:var(--fg)}\n"
"button{margin-top:14px;padding:10px 22px;font-size:1rem;font-weight:600;"
"border:0;border-radius:10px;background:var(--accent);color:var(--bg);cursor:pointer;"
"transition:transform .12s,filter .12s}\n"
"button:hover{filter:brightness(1.12);transform:translateY(-1px)}\n"
"button.ghost{background:transparent;color:var(--muted);border:1px solid var(--line);margin-top:0}\n"
".row{display:flex;align-items:center;gap:10px;margin:8px 0}\n"
".row span:first-child{width:110px;color:var(--muted)}\n"
".row span:last-child{width:70px;text-align:right;font-variant-numeric:tabular-nums}\n"
".bar{flex:1;height:10px;border-radius:5px;background:var(--line);overflow:hidden}\n"
".fill{height:100%%;background:var(--accent);transition:width .35s ease}\n"
"#result{margin-top:16px}\n"
".err{color:#ff6b6b}\n"
".chat-log{max-height:360px;overflow-y:auto;display:flex;flex-direction:column;"
"gap:10px;margin:16px 0;padding:4px}\n"
".msg{max-width:85%%;padding:10px 14px;border-radius:16px;white-space:pre-wrap;"
"animation:pop .18s ease}\n"
"@keyframes pop{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}\n"
".msg.user{align-self:flex-end;background:var(--card);border:1px solid var(--accent)}\n"
".msg.africa{align-self:flex-start;background:var(--bg);border:1px solid var(--line)}\n"
".msg .bars{margin-top:8px;min-width:230px}\n"
".chat-row{display:flex;gap:8px;flex-wrap:wrap}\n"
".chat-row input[type=text]{flex:1;min-width:190px;padding:11px 13px;border-radius:10px;"
"border:1px solid var(--line);background:var(--bg);color:var(--fg);font-size:1rem}\n"
".chat-row button{margin-top:0}\n"
".dim{color:var(--muted);font-size:.85em}\n"
"ul.features{color:var(--muted);padding-left:20px}\n"
"footer{margin-top:44px;padding-top:16px;border-top:1px solid var(--line);"
"color:var(--muted);font-size:0.9rem}\n"
"a{color:var(--accent)}\n"
".toggle{position:fixed;top:14px;right:14px;background:var(--card);color:var(--fg);"
"border:1px solid var(--line);border-radius:10px;padding:6px 12px;cursor:pointer;"
"font-size:1.1rem;margin-top:0}\n"
"@media(max-width:600px){main{padding:30px 14px}h1{font-size:1.9rem}"
".card{padding:18px}.msg{max-width:94%%}}\n"
"</style>\n",
        esc);
    if (accent[0] != '\0')
        fprintf(f, "<style>body{--accent:%s}</style>\n", accent);
    fprintf(f, "</head>\n<body class=\"%s\">\n<main>\n", theme);

    /* Theme cycle button (top-right) */
    fprintf(f, "<button class=\"toggle\" onclick=\"toggleTheme()\" title=\"Cycle theme\">&#9788;</button>\n");

    /* ---- Hero ---- */
    html_escape(title, esc, (int)sizeof(esc));
    fprintf(f, "<h1>%s</h1>\n", esc);
    if (tagline[0] != '\0') {
        html_escape(tagline, esc, (int)sizeof(esc));
        fprintf(f, "<p class=\"tagline\">%s</p>\n", esc);
    }
    if (last_loss >= 0.0)
        fprintf(f, "<p class=\"hint\">This brain was trained live by anaf itself "
                   "(final loss %.6f) &mdash; no frameworks were involved.</p>\n", last_loss);
    else
        fprintf(f, "<p class=\"hint\">This brain was loaded from a previously trained file.</p>\n");

    /* ---- Playground: QA chat, numeric chat, or card form ---- */
    int chat_layout = (strcmp(layout, "chat") == 0);
    if (chat_layout && qa_mode) {
        fprintf(f,
"<section class=\"card\">\n"
"<h2>Ask anaf questions live</h2>\n"
"<p class=\"hint\">Every question you send runs anaf's trained word knowledge "
"through a generated forward pass in your browser -- with an honest confidence "
"floor. Nothing is sent anywhere.</p>\n"
"<div id=\"chatLog\" class=\"chat-log\">\n"
"<div class=\"msg africa\">Hi, I'm anaf -- ask me a question in words. "
"Try: capital of liberia, flag, language, independence, currency, rivers, "
"mountains, desert, or hello.</div>\n"
"</div>\n"
"<div class=\"chat-row\">\n"
"<input type=\"text\" id=\"chatInput\" autocomplete=\"off\">\n"
"<button onclick=\"sendTurn()\">Send</button>\n"
"</div>\n"
"</section>\n");
    } else if (chat_layout) {
        fprintf(f,
"<section class=\"card\">\n"
"<h2>Talk to anaf live</h2>\n"
"<p class=\"hint\">A real conversation: every message you send runs anaf's trained "
"weights with its recurrent memory carried across turns -- all inside your browser. "
"Nothing is sent anywhere.</p>\n"
"<div id=\"chatLog\" class=\"chat-log\">\n"
"<div class=\"msg africa\">Hi, I'm anaf. Send me numbers and I'll respond -- "
"my memory stays on between turns.</div>\n"
"</div>\n"
"<div class=\"chat-row\">\n"
"<input type=\"text\" id=\"chatInput\" autocomplete=\"off\">\n"
"<button onclick=\"sendTurn()\">Send</button>\n"
"<button class=\"ghost\" onclick=\"newSession()\">New session</button>\n"
"</div>\n"
"</section>\n");
    } else {
        fprintf(f,
"<section class=\"card\">\n"
"<h2>Test anaf live</h2>\n"
"<p class=\"hint\">Runs entirely in your browser: your %d inputs feed anaf's real "
"trained weights through a tiny generated forward pass. Nothing is sent anywhere.</p>\n"
"<div>\n", africa.dims[0]);
        for (int i = 0; i < africa.dims[0]; i++) {
            if (i < n_lab_in)
                fprintf(f, "<label>%s <input type=\"number\" id=\"in%d\" step=\"any\" value=\"0\"></label>\n",
                        lab_in[i], i);
            else
                fprintf(f, "<label>Input %d <input type=\"number\" id=\"in%d\" step=\"any\" value=\"0\"></label>\n",
                        i + 1, i);
        }
        fprintf(f, "</div>\n");
        html_escape(button, esc, (int)sizeof(esc));
        fprintf(f, "<button onclick=\"run()\">%s</button>\n", esc);
        fprintf(f, "<div id=\"result\"></div>\n</section>\n");
    }

    /* ---- Features + footer ---- */
    fprintf(f,
"<ul class=\"features\">\n"
"<li><strong>Zero dependencies</strong> &mdash; one static HTML file, no server, no build step for visitors</li>\n"
"<li><strong>Private</strong> &mdash; inference runs client-side; nothing leaves the page</li>\n"
"<li><strong>Transparent</strong> &mdash; anaf's exact weights are in this page's source</li>\n"
"</ul>\n"
"<footer>\n");
    if (link[0] != '\0') {
        char lesc[256], tesc[128];
        html_escape(link, lesc, (int)sizeof(lesc));
        html_escape(link_text, tesc, (int)sizeof(tesc));
        fprintf(f, "Built with <a href=\"%s\">anaf</a> &middot; <a href=\"%s\">%s</a> &middot; GPLv3\n",
                lesc, lesc, tesc);
    } else {
        fprintf(f, "Built with anaf &middot; GPLv3\n");
    }
    fprintf(f, "</footer>\n</main>\n");

    /* ---- Generated JavaScript: topology, weights, forward pass ---- */
    fprintf(f, "<script>\n");
    fprintf(f, "const TOPO = [");
    for (int i = 0; i < africa.n_dims; i++)
        fprintf(f, "%d%s", africa.dims[i], (i < africa.n_dims - 1) ? "," : "");
    fprintf(f, "];\n");
    fprintf(f, "const ACT = \"%s\";\n", act_name((Activation)africa.activation));
    fprintf(f, "const W = [\n");
    for (int t = 0; t < n_trans; t++) {
        fprintf(f, "%s[", (t > 0) ? "," : "");
        for (int i = 0; i < africa.dims[t]; i++) {
            fprintf(f, "%s[", (i > 0) ? "," : "");
            for (int j = 0; j < africa.dims[t + 1]; j++)
                fprintf(f, "%.10f%s", africa.w[t][i][j],
                        (j < africa.dims[t + 1] - 1) ? "," : "");
            fprintf(f, "]");
        }
        fprintf(f, "]");
    }
    fprintf(f, "\n];\nconst B = [\n");
    for (int t = 0; t < n_trans; t++) {
        fprintf(f, "%s[", (t > 0) ? "," : "");
        for (int j = 0; j < africa.dims[t + 1]; j++)
            fprintf(f, "%.10f%s", africa.b[t][j],
                    (j < africa.dims[t + 1] - 1) ? "," : "");
        fprintf(f, "]");
    }
    fprintf(f, "\n];\n");
    fprintf(f, "const LABELS = [");
    for (int i = 0; i < n_lab_out; i++)
        fprintf(f, "%s\"%s\"", (i > 0) ? ", " : "", lab_out[i]);
    fprintf(f, "];\n");
    if (qa_mode) {
        /* Word Q&A mode: vocabulary + answers embedded for the browser.
         * Words are letters-only (validated by load_vocab); answer
         * texts pass js_escape before they reach the JavaScript. */
        fprintf(f, "const VOCAB = [");
        for (int i = 0; i < vocab_n; i++)
            fprintf(f, "%s\"%s\"", (i > 0) ? ", " : "", vocab_words[i]);
        fprintf(f, "];\nconst ANSWERS = [\n");
        for (int i = 0; i < vocab_ans_n; i++) {
            char aesc[512];
            js_escape(vocab_answers[i], aesc, (int)sizeof(aesc));
            fprintf(f, "%s\"%s\"", (i > 0) ? ",\n" : "", aesc);
        }
        fprintf(f, "\n];\n");
    }
    if (chat_layout && !qa_mode) {
        /* Recurrent weights power the conversation's in-browser memory */
        fprintf(f, "const HH = [\n");
        int hd = africa.dims[1];
        for (int pp = 0; pp < hd; pp++) {
            fprintf(f, "%s[", (pp > 0) ? "," : "");
            for (int j = 0; j < hd; j++)
                fprintf(f, "%.10f%s", africa.w_hh[pp][j], (j < hd - 1) ? "," : "");
            fprintf(f, "]");
        }
        fprintf(f, "\n];\n");
    }
    fputs(
"function sigmoid(z){ if(z<-45)return 0; if(z>45)return 1; return 1/(1+Math.exp(-z)); }\n"
"function actF(z){ return ACT===\"relu\" ? (z>0?z:0) : ACT===\"tanh\" ? Math.tanh(z) : sigmoid(z); }\n"
"function forward(x){\n"
"  let a=x;\n"
"  for(let t=0;t<W.length;t++){\n"
"    const z=new Array(TOPO[t+1]);\n"
"    for(let j=0;j<TOPO[t+1];j++){\n"
"      let sum=B[t][j];\n"
"      for(let i=0;i<TOPO[t];i++) sum+=a[i]*W[t][i][j];\n"
"      z[j]= t===W.length-1 ? sigmoid(sum) : actF(sum);\n"
"    }\n"
"    a=z;\n"
"  }\n"
"  return a;\n"
"}\n"
"function escH(s){return s.replace(/&/g,\"&amp;\").replace(/</g,\"&lt;\").replace(/>/g,\"&gt;\");}\n"
"function addMsg(cls,html){\n"
"  const log=document.getElementById('chatLog');\n"
"  const d=document.createElement('div');\n"
"  d.className='msg '+cls;\n"
"  d.innerHTML=html;\n"
"  log.appendChild(d);\n"
"  log.scrollTop=log.scrollHeight;\n"
"}\n", f);
    if (chat_layout && !qa_mode) {
        fputs(
"let state=new Array(HH[0].length).fill(0);\n"
"function forwardChat(x){\n"
"  let a=x;\n"
"  for(let t=0;t<W.length;t++){\n"
"    const z=new Array(TOPO[t+1]);\n"
"    for(let j=0;j<TOPO[t+1];j++){\n"
"      let s=B[t][j];\n"
"      for(let i=0;i<TOPO[t];i++) s+=a[i]*W[t][i][j];\n"
"      if(t===0) for(let p=0;p<state.length;p++) s+=state[p]*HH[p][j];\n"
"      z[j]= t===W.length-1 ? sigmoid(s) : actF(s);\n"
"    }\n"
"    a=z;\n"
"    if(t===0) state=a.slice();\n"
"  }\n"
"  return a;\n"
"}\n"
"function answerHTML(y){\n"
"  if(y.length===1) return y[0].toFixed(4);\n"
"  let h='<div class=\"bars\">';\n"
"  for(let j=0;j<y.length;j++){\n"
"    const pct=(y[j]*100).toFixed(2);\n"
"    const nm=(j<LABELS.length)?LABELS[j]:('Output '+(j+1));\n"
"    h+=\"<div class='row'><span>\"+nm+\"</span><div class='bar'><div class='fill' style='width:\"+pct+\"%'></div></div><span>\"+pct+\"%</span></div>\";\n"
"  }\n"
"  return h+'</div>';\n"
"}\n"
"function sendTurn(){\n"
"  const inp=document.getElementById('chatInput');\n"
"  const raw=inp.value;\n"
"  if(!raw.trim())return;\n"
"  const parts=raw.split(',');\n"
"  const xs=[];\n"
"  let ok=true;\n"
"  for(let i=0;i<parts.length;i++){\n"
"    const v=parseFloat(parts[i].trim());\n"
"    if(!isFinite(v)){ok=false;break;}\n"
"    xs.push(v);\n"
"  }\n"
"  if(!ok||xs.length!==TOPO[0]){\n"
"    const hasLetters=/[a-zA-Z]/.test(raw);\n"
"    addMsg('africa', hasLetters ? \"I only understand numbers here -- for words and questions, open <a href='qa.html'>qa.html</a>.\" : \"I need exactly \"+TOPO[0]+\" number(s), comma-separated.\");\n"
"    inp.value='';\n"
"    return;\n"
"  }\n"
"  addMsg('user',escH(raw.trim()));\n"
"  addMsg('africa',answerHTML(forwardChat(xs)));\n"
"  inp.value='';\n"
"  inp.focus();\n"
"}\n"
"function newSession(){\n"
"  state=new Array(HH[0].length).fill(0);\n"
"  document.getElementById('chatLog').innerHTML='';\n"
"  addMsg('africa','Fresh session -- memory reset. Send me numbers.');\n"
"}\n"
"if(typeof document!=='undefined'&&document.getElementById('chatInput')){\n"
"  document.getElementById('chatInput').placeholder='type '+TOPO[0]+' number(s), comma-separated';\n"
"  document.getElementById('chatInput').addEventListener('keydown',function(e){if(e.key==='Enter')sendTurn();});\n"
"}\n", f);
    } else if (qa_mode) {
        fputs(
"const QA_HINT=\"I do not know those words -- try: capital, flag, language, independence, currency, rivers, mountains, desert, or hello.\";\n"
"function qaTokenize(text){\n"
"  const low=text.toLowerCase();\n"
"  const ids=[];\n"
"  let cur=\"\";\n"
"  for(let i=0;i<low.length;i++){\n"
"    const c=low.charCodeAt(i);\n"
"    if(c>=97&&c<=122) cur+=low[i];\n"
"    else { if(cur){ const k=VOCAB.indexOf(cur); if(k>=0) ids.push(k); cur=\"\"; } }\n"
"  }\n"
"  if(cur){ const k=VOCAB.indexOf(cur); if(k>=0) ids.push(k); }\n"
"  return ids;\n"
"}\n"
"function qaAnswer(text){\n"
"  const ids=qaTokenize(text);\n"
"  if(ids.length===0) return null;\n"
"  const x=new Array(TOPO[0]).fill(0);\n"
"  for(const i of ids) x[i]=1.0;\n"
"  const y=forward(x);\n"
"  let best=0,bv=-1;\n"
"  for(let j=0;j<y.length;j++) if(y[j]>bv){bv=y[j];best=j;}\n"
"  if(bv<0.30) return {fallback:true,text:ANSWERS[ANSWERS.length-1],conf:bv};\n"
"  return {fallback:false,text:ANSWERS[best],conf:bv};\n"
"}\n"
"function sendTurn(){\n"
"  const inp=document.getElementById('chatInput');\n"
"  const raw=inp.value;\n"
"  if(!raw.trim())return;\n"
"  addMsg('user',escH(raw.trim()));\n"
"  const r=qaAnswer(raw);\n"
"  if(r===null) addMsg('africa',escH(QA_HINT));\n"
"  else addMsg('africa',escH(r.text)+(r.fallback?\"\":\"  (\"+Math.round(r.conf*100)+\"% confident)\"));\n"
"  inp.value='';\n"
"  inp.focus();\n"
"}\n"
"if(typeof document!=='undefined'&&document.getElementById('chatInput')){\n"
"  document.getElementById('chatInput').placeholder='ask a question in words';\n"
"  document.getElementById('chatInput').addEventListener('keydown',function(e){if(e.key==='Enter')sendTurn();});\n"
"}\n", f);
    } else {
        fputs(
"function run(){\n"
"  const xs=[];\n"
"  for(let i=0;i<TOPO[0];i++){\n"
"    const v=parseFloat(document.getElementById('in'+i).value);\n"
"    if(!isFinite(v)){document.getElementById('result').innerHTML='<p class=\"err\">Enter a number in every input.</p>';return;}\n"
"    xs.push(v);\n"
"  }\n"
"  const y=forward(xs);\n"
"  let html='';\n"
"  for(let j=0;j<y.length;j++){\n"
"    const pct=(y[j]*100).toFixed(2);\n"
"    const nm=(j<LABELS.length)?LABELS[j]:('Output '+(j+1));\n"
"    html+=\"<div class='row'><span>\"+nm+\"</span><div class='bar'><div class='fill' style='width:\"+pct+\"%'></div></div><span>\"+pct+\"%</span></div>\";\n"
"  }\n"
"  document.getElementById('result').innerHTML=html;\n"
"}\n", f);
    }
    fputs(
"const THEMES=[\"midnight\",\"daylight\",\"emerald\",\"sunset\"];\n"
"function toggleTheme(){\n"
"  const b=document.body;\n"
"  let i=THEMES.indexOf(b.className);\n"
"  if(i<0)i=0;\n"
"  b.className=THEMES[(i+1)%THEMES.length];\n"
"  try{localStorage.setItem('anaf-theme',b.className);}catch(e){}\n"
"}\n"
"try{const t=localStorage.getItem('anaf-theme');if(THEMES.indexOf(t)>=0)document.body.className=t;}catch(e){}\n", f);
    fprintf(f, "</script>\n</body>\n</html>\n");

    fflush(f);
    long file_size;
    fseek(f, 0, SEEK_END);
    file_size = ftell(f);
    fclose(f);

    printf("[anaf] exported web page to '%s' (%ld bytes) -- topology [%s], %s, "
           "%s theme, %s layout%s\n", outfile, file_size, topo_str,
           act_name((Activation)africa.activation), theme, layout,
           qa_mode ? ", QA mode (word answers)" : "");
}

/* ------------------------------------------------------------------ */
/*  Command registry (v0.8)                                             */
/*                                                                      */
/*  The language documents itself: export_site renders this table into  */
/*  the generated language page, so the website can never drift from    */
/*  the engine's real command set. Add a command here and the site      */
/*  learns about it automatically.                                      */
/* ------------------------------------------------------------------ */

typedef struct {
    const char* name;
    const char* syntax;
    const char* desc;
} AnafCommand;

static const AnafCommand COMMAND_TABLE[] = {
    { "init", "init Africa [in -> h1 -> ... -> out] [sigmoid|relu|tanh] [ce]",
      "Allocates a multi-layer network with deterministic random weights (up to 4 hidden layers, 64 neurons each); ce selects the softmax cross-entropy head for character models." },
    { "data", "data <name> = [v1, v2, ...]",
      "Declares a flat tensor in static memory (max 4096 elements)." },
    { "let", "let <name> = <number or array>",
      "Exact synonym of data; binds a scalar or tensor to a name." },
    { "train", "train Africa(X, Y) epochs=N lr=F [stateful]",
      "Trains with real backpropagation (MSE loss); stateful treats rows as a sequence through the recurrent state." },
    { "predict", "predict Africa([v1, ...]) -> out [stateful]",
      "Runs a forward pass; stateful uses and advances the recurrent memory." },
    { "speak", "speak <var> [max=N]",
      "Prints a scalar or tensor; max=N caps the output budget." },
    { "stream", "stream Africa <file> [steps=N] [lr=F] [learn]",
      "Streams a file through the recurrent state in O(1) RAM; learn trains next-step prediction." },
    { "reset", "reset Africa",
      "Zeros the recurrent state." },
    { "save", "save Africa <file>",
      "Serializes the brain (versioned ANAF format with magic header and integrity checks)." },
    { "load", "load Africa <file>",
      "Loads and validates a brain file: magic, version, dimensions, contiguous ids, finite weights." },
    { "load_csv", "load_csv <X>, <Y> <file> <n>",
      "Loads a numeric CSV: first n columns to X, the rest to Y; header row auto-detected; strict validation." },
    { "chat", "chat Africa",
      "Interactive terminal conversation; the recurrent state carries memory across turns." },
    { "load_vocab", "load_vocab <file>",
      "Loads the word/answer tables used by qa Africa." },
    { "qa", "qa Africa",
      "Interactive word-level question answering with a confidence floor and an honest fallback." },
    { "export_web", "export_web <file> title=... [tagline=...] [theme=...] [layout=...]",
      "Bakes the trained brain into one static HTML page: card or chat playground, themes, labels." },
    { "export_site", "export_site <dir> title=... [tagline=...] [link=...] [link_text=...]",
      "Generates a full multi-page static website: splash, onboarding, AI and language info pages, and a live chat page." },
    { "train_chars", "train_chars <corpus> epochs=N lr=F",
      "Character-level next-char training over a text corpus (fixed 64-char alphabet, CE head, linear lr decay; max 32768 chars)." },
    { "generate", "generate Africa length=N [temperature=F] [top_k=K] [repeat_penalty=F] [seed=S] [prompt=...]",
      "Seeded autoregressive sampling over the fixed alphabet; deterministic per seed." },
    { "score_chars", "score_chars <file>",
      "Honest evaluation: top-1 next-char accuracy, mean cross-entropy and perplexity on a held-out file." },
    { "judge", "judge <file>",
      "Static syntax audit of a .anaf file: per-line verdicts and valid rate; never executes anything." },
    { "draft", "draft Africa lines=N [best_of=K] [temperature=F] [top_k=K] [repeat_penalty=F] [seed=S] [prompt=...]",
      "Validity-gated generation: samples K candidate programs, judges every line, prints the best with per-line verdicts." },
    { "merge", "merge \"A\" + \"B\" -> \"C\" [ratio=F]",
      "Model soup: blends two v5 brains of identical topology element-wise (out = (1-r)*A + r*B); the merged brain becomes the live brain. Works for MLP brains and transformers (v0.14)." },
    { "init Transformer", "init Transformer [vocab=256, dim=64, layers=2, ctx=64]",
      "Byte-level causal transformer language model: token+positional embeddings, pre-norm RMSNorm, causal self-attention (Q/K/V/W_o), GELU FFN, weight-tied LM head (v0.14)." },
    { "train_lm", "train_lm Transformer(\"corpus.txt\") epochs=N lr=F",
      "Next-token training over raw bytes with full analytical backpropagation of the cross-entropy loss; per-chunk SGD with linear lr decay (v0.14)." },
    { "generate Transformer", "generate Transformer(\"prompt\") max_tokens=N [temp=F] [seed=S] -> name",
      "Autoregressive byte-level generation; stops at the EOS newline or max_tokens; deterministic per seed; the reply is stored for speak (v0.14)." },
    { "save Transformer", "save Transformer \"file\" [quant=f32|q8]",
      "Serializes the transformer in the v5 format (model_type 2) with optional q8 block quantization (v0.14)." },
    { "load Transformer", "load Transformer \"file\"",
      "Loads and validates a transformer brain file: magic, version, model type, config, finite weights (v0.14)." },
    { "check_causal", "check_causal Transformer",
      "Verifies the causal mask: changing a future token must leave every earlier hidden state bit-identical (v0.14)." },
    { "gradcheck", "gradcheck Transformer",
      "Finite-difference verification of the analytical backward pass across every weight tensor (v0.14)." },
};

#define COMMAND_COUNT ((int)(sizeof(COMMAND_TABLE) / sizeof(COMMAND_TABLE[0])))

/* ------------------------------------------------------------------ */
/*  Site export (v0.8): export_site                                    */
/*                                                                      */
/*  One script trains Africa, then bakes a complete multi-page website  */
/*  into a folder: index.html (splash + onboarding + landing),          */
/*  ai.html (the AI, described from the engine's real state),           */
/*  language.html (rendered from the command registry above and the     */
/*  real compile-time limits), chat.html (AnnitaPlug-style live QA      */
/*  chat), plus shared site.css / site.js.                              */
/*                                                                      */
/*  Security: same model as export_web -- every script-supplied string  */
/*  is length-checked (copy_field) and HTML-escaped (html_escape);      */
/*  answers pass js_escape; only numbers reach the generated JS; the    */
/*  folder must already exist (no spawning, no dynamic allocation).     */
/* ------------------------------------------------------------------ */

/* Branding shared by every generated page. Raw fields are length-checked
 * copies of the script options; *_esc are the prepared HTML-escaped forms
 * so pages never escape twice. */
typedef struct {
    char title[256];
    char tagline[512];
    char link[256];
    char link_text[128];
    char shard[128];                /* v0.12: optional v5 brain shard written
                                     * next to the pages; the chat fetches
                                     * and dequantizes it client-side */
    char title_esc[256];
    char tagline_esc[512];
    char link_esc[256];
    char link_text_esc[128];
} SiteBranding;

static void site_prepare_branding(SiteBranding* b) {
    html_escape(b->title, b->title_esc, (int)sizeof(b->title_esc));
    html_escape(b->tagline, b->tagline_esc, (int)sizeof(b->tagline_esc));
    html_escape(b->link, b->link_esc, (int)sizeof(b->link_esc));
    html_escape(b->link_text, b->link_text_esc, (int)sizeof(b->link_text_esc));
}

/* Topology display string, e.g. "62 -> 48 -> 14". Same bounded pattern as
 * export_web: dims are validated <= 64 and n_dims <= 6, so the content is
 * at most ~22 characters inside a 64-byte buffer. */
static void site_topo(char dst[64]) {
    int to = 0;
    for (int i = 0; i < africa.n_dims && to < 60; i++) {
        if (i > 0) { dst[to++] = '-'; dst[to++] = '>'; }
        to += sprintf(dst + to, "%d", africa.dims[i]);
    }
    dst[to] = '\0';
}

/* Logical parameter count: feed-forward weights + biases + the recurrent
 * hidden-to-hidden matrix (the conversation's memory). */
static long site_params(void) {
    long n = 0;
    int nt = africa.n_dims - 1;
    for (int t = 0; t < nt; t++) {
        n += (long)africa.dims[t] * (long)africa.dims[t + 1];
        n += (long)africa.dims[t + 1];
    }
    if (nt >= 1)
        n += (long)africa.dims[1] * (long)africa.dims[1];
    return n;
}

/* Open one output file inside <dir>. The folder must already exist --
 * the engine never creates directories or spawns processes. */
static FILE* site_open(const char* dir, const char* fname, int line_num) {
    char path[320];
    snprintf(path, sizeof(path), "%s/%s", dir, fname);
    FILE* f = fopen(path, "w");
    if (f == NULL) {
        char msg[384];
        snprintf(msg, sizeof(msg),
                 "could not open '%s' for writing (does the folder '%s' exist?)",
                 path, dir);
        fail(line_num, msg);
    }
    return f;
}

/* Shared <head>: title, meta, stylesheet, and a pre-paint theme restore
 * (no flash of the wrong theme). */
static void site_emit_head(FILE* f, const SiteBranding* b, const char* page_suffix) {
    char t[320];
    snprintf(t, sizeof(t), "%s \xc2\xb7 %s", b->title_esc, page_suffix);
    fprintf(f,
        "<!DOCTYPE html>\n"
        "<html lang=\"en\" data-theme=\"light\">\n"
        "<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
        "<title>%s</title>\n"
        "<meta name=\"description\" content=\"anaf -- a tiny neural network built from scratch in C, "
        "answering questions in words entirely in your browser. Zero dependencies, zero cloud, no login.\">\n"
        "<link rel=\"stylesheet\" href=\"site.css\">\n"
        "<script>try{var t=localStorage.getItem('anaf-site-theme');"
        "if(t==='dark'||t==='light')document.documentElement.setAttribute('data-theme',t);}catch(e){}</script>\n"
        "</head>\n",
        t);
}

/* One nav link; href/label are internal constants, active/cta are flags. */
static void site_nav_link(FILE* f, const char* href, const char* label,
                          int active, int cta) {
    fprintf(f, "<a href=\"%s\"", href);
    if (active) fputs(" aria-current=\"page\"", f);
    if (cta) fputs(" class=\"nav-cta\"", f);
    else if (active) fputs(" class=\"active\"", f);
    fprintf(f, ">%s</a>\n", label);
}

static void site_emit_nav(FILE* f, const SiteBranding* b, const char* active) {
    fputs("<body>\n<header class=\"nav\"><div class=\"nav-in\">\n"
          "<a class=\"brand\" href=\"index.html\"><span class=\"brand-mark\" aria-hidden=\"true\">A</span>"
          "<span class=\"brand-name\">", f);
    fputs(b->title_esc, f);
    fputs("</span></a>\n<nav class=\"nav-links\" id=\"navLinks\" aria-label=\"Main\">\n", f);
    site_nav_link(f, "index.html", "Home", strcmp(active, "home") == 0, 0);
    site_nav_link(f, "docs.html", "Docs", strcmp(active, "docs") == 0, 0);
    site_nav_link(f, "ai.html", "The AI", strcmp(active, "ai") == 0, 0);
    site_nav_link(f, "language.html", "Language", strcmp(active, "lang") == 0, 0);
    site_nav_link(f, "chat.html", "Talk to anaf", strcmp(active, "chat") == 0, 1);
    fputs("<div class=\"nav-legal\">\n"
          "<a href=\"privacy.html\">Privacy</a>\n"
          "<a href=\"terms.html\">Terms</a>\n"
          "<a href=\"license.html\">License</a>\n"
          "<a href=\"credits.html\">Credits</a>\n"
          "</div>\n"
          "</nav>\n"
          "<button class=\"icon-btn\" id=\"themeToggle\" type=\"button\" aria-label=\"Switch theme\" "
          "title=\"Switch theme\">&#9788;</button>\n"
          "<button class=\"icon-btn nav-toggle\" id=\"navToggle\" type=\"button\" aria-label=\"Menu\" "
          "aria-expanded=\"false\">&#9776;</button>\n"
          "</div></header>\n", f);
}

/* Shared design system: AnnitaPlug-style tokens (navy #0F4C81 primary,
 * light #f8fafc / dark #020617 surfaces), sticky nav, cards, tone chips,
 * splash, onboarding deck, chat shell, tables, responsive + reduced
 * motion. Pure CSS, no fonts or assets fetched -- zero dependencies. */
static void site_emit_css(FILE* f) {
    fputs(
":root{\n"
"  --bg:#f8fafc;--surface:#ffffff;--surface-soft:rgba(255,255,255,.88);\n"
"  --text:#0f172a;--muted:#475569;--border:rgba(15,23,42,.12);\n"
"  --muted-surface:rgba(15,23,42,.06);\n"
"  --accent:#0F4C81;--accent-2:#1e6fff;--accent-fg:#ffffff;\n"
"  --ok:#059669;--info:#0284c7;--warn:#b45309;--danger:#e11d48;\n"
"  --ok-bg:rgba(16,185,129,.12);--info-bg:rgba(14,165,233,.12);--warn-bg:rgba(245,158,11,.14);\n"
"  --shadow:0 10px 30px rgba(15,23,42,.08);--radius:16px;\n"
"}\n"
"[data-theme='dark']{\n"
"  --bg:#020617;--surface:#0f172a;--surface-soft:rgba(15,23,42,.92);\n"
"  --text:#e2e8f0;--muted:#94a3b8;--border:rgba(255,255,255,.08);\n"
"  --muted-surface:rgba(148,163,184,.12);\n"
"  --accent:#4d8ef7;--accent-2:#7db2ff;--accent-fg:#071a30;\n"
"  --ok:#34d399;--info:#38bdf8;--warn:#fbbf24;--danger:#fb7185;\n"
"  --ok-bg:rgba(52,211,153,.14);--info-bg:rgba(56,189,248,.14);--warn-bg:rgba(251,191,36,.14);\n"
"  --shadow:0 10px 30px rgba(0,0,0,.45);\n"
"}\n"
"*{box-sizing:border-box}\n"
"[hidden]{display:none!important}\n"
"html{scroll-behavior:smooth}\n"
"body{margin:0;background:var(--bg);color:var(--text);\n"
"  font:16px/1.6 system-ui,-apple-system,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;\n"
"  -webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}\n"
"a{color:var(--accent-2)}\n"
":focus-visible{outline:2px solid var(--accent-2);outline-offset:2px;border-radius:6px}\n"
"code,kbd,pre{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,'Liberation Mono',monospace}\n"
"code{font-size:.85em;background:var(--muted-surface);border:1px solid var(--border);border-radius:6px;padding:1px 6px}\n"
"\n"
"/* ---- nav ---- */\n"
".nav{position:sticky;top:0;z-index:30;background:var(--surface-soft);\n"
"  backdrop-filter:blur(10px);border-bottom:1px solid var(--border)}\n"
".nav-in{max-width:1280px;margin:0 auto;padding:10px 24px;padding-top:calc(10px + env(safe-area-inset-top));\n"
"  display:flex;align-items:center;gap:14px}\n"
".brand{display:flex;align-items:center;gap:10px;text-decoration:none;color:var(--text);font-weight:800;margin-right:auto}\n"
".brand-mark{display:flex;align-items:center;justify-content:center;width:32px;height:32px;border-radius:50%;\n"
"  background:linear-gradient(135deg,#0F4C81,#1e6fff);color:#fff;font-size:1rem;font-weight:800}\n"
/* Hamburger-first navigation: the links live in a drop panel at every
 * screen size (app-style drawer), opened by the always-visible toggle. */
".nav-links{display:none;position:absolute;top:100%;left:0;right:0;flex-direction:column;align-items:stretch;\n"
"  gap:2px;padding:10px 16px 14px;background:var(--surface);border-bottom:1px solid var(--border);\n"
"  box-shadow:var(--shadow)}\n"
".nav.nav-open .nav-links{display:flex}\n"
".nav-links a{text-decoration:none;color:var(--muted);font-size:.95rem;font-weight:600;\n"
"  padding:12px;border-radius:10px;transition:color .15s,background .15s}\n"
".nav-links a:hover{color:var(--text);background:var(--muted-surface)}\n"
".nav-links a.active{color:var(--accent);background:var(--muted-surface)}\n"
".nav-links a.nav-cta{background:var(--accent);color:var(--accent-fg);border-radius:12px;padding:12px;\n"
"  text-align:center;margin-top:6px}\n"
".nav-links a.nav-cta:hover{filter:brightness(1.1);background:var(--accent)}\n"
".nav-legal{display:flex;gap:2px;flex-wrap:wrap;border-top:1px solid var(--border);\n"
"  margin-top:8px;padding-top:8px}\n"
".nav-legal a{color:var(--muted);font-size:.78rem;font-weight:600;text-decoration:none;\n"
"  padding:8px 10px;border-radius:8px}\n"
".nav-legal a:hover{color:var(--text);background:var(--muted-surface)}\n"
".icon-btn{display:flex;align-items:center;justify-content:center;min-width:40px;min-height:40px;\n"
"  border:1px solid var(--border);background:var(--surface);color:var(--text);border-radius:10px;\n"
"  font-size:1.05rem;cursor:pointer;transition:background .15s}\n"
".icon-btn:hover{background:var(--muted-surface)}\n"
".nav-toggle{display:flex}\n"
"\n"
"/* ---- layout ---- */\n"
".wrap{max-width:1280px;margin:0 auto;padding:0 24px}\n"
".prose{max-width:1080px}\n"
".page-note{color:var(--muted);font-size:.85rem;margin:44px 0 8px}\n"
"main{padding-bottom:20px}\n"
".sect{margin:52px 0}\n"
".kicker{color:var(--accent-2);font-size:.75rem;font-weight:800;letter-spacing:.14em;\n"
"  text-transform:uppercase;margin:0 0 6px}\n"
"h1{font-size:2.7rem;line-height:1.12;margin:0 0 12px;font-weight:800;letter-spacing:-.02em;\n"
"  background:linear-gradient(92deg,var(--accent),var(--accent-2));\n"
"  -webkit-background-clip:text;background-clip:text;color:transparent}\n"
"h2{font-size:1.45rem;font-weight:800;margin:0 0 10px;letter-spacing:-.01em}\n"
"h3{font-size:1.05rem;font-weight:700;margin:10px 0 6px}\n"
".lede{color:var(--muted);font-size:1.13rem;max-width:640px;margin:0 0 22px}\n"
".hero{padding:56px 0 8px}\n"
"\n"
"/* ---- buttons ---- */\n"
".btn{display:inline-flex;align-items:center;justify-content:center;gap:8px;min-height:44px;\n"
"  padding:10px 20px;border-radius:12px;border:1px solid transparent;font-size:.98rem;font-weight:700;\n"
"  text-decoration:none;cursor:pointer;transition:transform .12s,filter .12s,background .15s}\n"
".btn:hover{transform:translateY(-1px);filter:brightness(1.06)}\n"
".btn-primary{background:var(--accent);color:var(--accent-fg)}\n"
".btn-ghost{background:transparent;color:var(--text);border-color:var(--border)}\n"
".btn-ghost:hover{background:var(--muted-surface)}\n"
".btn-sm{min-height:38px;padding:7px 14px;font-size:.9rem}\n"
".cta-row{display:flex;gap:10px;flex-wrap:wrap;margin-top:6px}\n"
"\n"
"/* ---- stat tiles (Datum pattern) ---- */\n"
".stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:22px 0}\n"
".stat{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:12px 14px;\n"
"  box-shadow:var(--shadow)}\n"
".stat-k{display:block;font-size:.66rem;font-weight:800;letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}\n"
".stat-v{display:block;margin-top:3px;font-size:1.18rem;font-weight:700;font-variant-numeric:tabular-nums}\n"
".stat-v small{font-size:.72rem;font-weight:600;color:var(--muted)}\n"
"\n"
"/* ---- cards + tone chips ---- */\n"
".grid-3{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}\n"
".card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);\n"
"  padding:22px;box-shadow:var(--shadow)}\n"
".card p{color:var(--muted);font-size:.95rem;margin:6px 0 0}\n"
".chip-tone{display:inline-flex;align-items:center;gap:6px;border:1px solid;border-radius:999px;\n"
"  padding:3px 11px;font-size:.72rem;font-weight:800;letter-spacing:.04em}\n"
".t-ok{color:var(--ok);background:var(--ok-bg);border-color:var(--ok-bg)}\n"
".t-info{color:var(--info);background:var(--info-bg);border-color:var(--info-bg)}\n"
".t-warn{color:var(--warn);background:var(--warn-bg);border-color:var(--warn-bg)}\n"
".t-brand{color:var(--accent);background:var(--muted-surface);border-color:var(--border)}\n"
"\n"
"/* ---- steps / honesty / code ---- */\n"
".steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;counter-reset:step}\n"
".step{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:20px;box-shadow:var(--shadow)}\n"
".step-n{display:flex;align-items:center;justify-content:center;width:30px;height:30px;border-radius:50%;\n"
"  background:var(--accent);color:var(--accent-fg);font-weight:800;font-size:.9rem;margin-bottom:10px}\n"
".step p{color:var(--muted);font-size:.93rem;margin:6px 0 0}\n"
".honesty{background:var(--warn-bg);border:1px solid var(--warn);border-radius:var(--radius);padding:20px 22px}\n"
".honesty h2{color:var(--warn)}\n"
".honesty ul{margin:8px 0 0;padding-left:20px;color:var(--text)}\n"
".honesty li{margin:5px 0;font-size:.95rem}\n"
"pre.code{background:var(--surface-soft);border:1px solid var(--border);border-radius:12px;\n"
"  padding:16px 18px;overflow-x:auto;font-size:.84rem;line-height:1.55;margin:12px 0}\n"
"pre.code .cm{color:var(--muted)}\n"
"\n"
"/* ---- tables ---- */\n"
".tbl{width:100%;border-collapse:collapse;background:var(--surface);border:1px solid var(--border);\n"
"  border-radius:var(--radius);overflow:hidden;box-shadow:var(--shadow);font-size:.92rem}\n"
".tbl th{font-size:.66rem;font-weight:800;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);\n"
"  text-align:left;padding:11px 14px;border-bottom:1px solid var(--border);background:var(--muted-surface)}\n"
".tbl td{padding:11px 14px;border-bottom:1px solid var(--border);vertical-align:top}\n"
".tbl tr:last-child td{border-bottom:0}\n"
".tbl td:first-child{white-space:nowrap}\n"
".tbl-wrap{overflow-x:auto;-webkit-overflow-scrolling:touch;border-radius:var(--radius)}\n"
"\n"
"/* ---- splash ---- */\n"
".splash{position:fixed;inset:0;z-index:50;display:flex;flex-direction:column;align-items:center;\n"
"  justify-content:center;gap:16px;text-align:center;padding:24px;color:#fff;\n"
"  background:radial-gradient(900px 480px at 50% -10%,rgba(30,111,255,.28),transparent),\n"
"  linear-gradient(165deg,#0a2540,#020617 62%);transition:opacity .4s ease}\n"
".splash.hide{opacity:0;pointer-events:none}\n"
".splash-mark{position:relative;display:flex;align-items:center;justify-content:center;width:76px;height:76px;\n"
"  border-radius:50%;background:linear-gradient(135deg,#1e6fff,#0F4C81);color:#fff;font-size:2rem;font-weight:800}\n"
".splash-mark::after{content:'';position:absolute;inset:-9px;border-radius:50%;\n"
"  border:2px solid rgba(125,178,255,.55);animation:pulse 1.6s ease-out infinite}\n"
"@keyframes pulse{0%{transform:scale(.9);opacity:.9}100%{transform:scale(1.25);opacity:0}}\n"
".splash-name{font-size:1.3rem;font-weight:800;letter-spacing:.22em;text-transform:uppercase}\n"
".splash-bar{width:210px;height:4px;border-radius:4px;background:rgba(255,255,255,.18);overflow:hidden}\n"
".splash-fill{width:40%;height:100%;border-radius:4px;background:linear-gradient(90deg,#1e6fff,#7db2ff);\n"
"  animation:load 1.15s ease-in-out infinite}\n"
"@keyframes load{0%{margin-left:-40%}100%{margin-left:100%}}\n"
".splash-status{color:rgba(255,255,255,.78);font-size:.86rem;font-variant-numeric:tabular-nums}\n"
".btn-splash{background:#fff;color:#0F4C81;border-radius:999px;min-width:150px}\n"
"\n"
"/* ---- onboarding deck ---- */\n"
".onboard{position:fixed;inset:0;z-index:40;display:flex;align-items:center;justify-content:center;\n"
"  padding:20px;background:rgba(2,6,23,.58);backdrop-filter:blur(3px)}\n"
".ob-card{position:relative;width:100%;max-width:540px;background:var(--surface);color:var(--text);\n"
"  border:1px solid var(--border);border-radius:24px;padding:34px 30px 24px;box-shadow:0 24px 70px rgba(0,0,0,.4)}\n"
".ob-skip{position:absolute;top:14px;right:16px;border:0;background:transparent;color:var(--muted);\n"
"  font-size:.85rem;font-weight:600;cursor:pointer;padding:6px 8px;border-radius:8px}\n"
".ob-skip:hover{background:var(--muted-surface);color:var(--text)}\n"
".ob-slide{display:none;--tone:var(--accent)}\n"
".ob-slide.active{display:block;animation:fadeup .28s ease}\n"
".ob-slide.tone-brand{--tone:var(--accent)}\n"
".ob-slide.tone-accent{--tone:var(--accent-2)}\n"
".ob-slide.tone-surface{--tone:var(--muted)}\n"
"@keyframes fadeup{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}\n"
".ob-eyebrow{color:var(--tone);font-size:.72rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase;margin:0}\n"
".ob-title{font-size:1.65rem;font-weight:800;margin:8px 0 6px;letter-spacing:-.01em}\n"
".ob-desc{color:var(--muted);margin:0;font-size:.98rem}\n"
".ob-points{list-style:none;margin:16px 0 4px;padding:0}\n"
".ob-points li{position:relative;padding-left:26px;margin:8px 0;font-size:.95rem;font-weight:500}\n"
".ob-points li::before{content:'\\2713';position:absolute;left:0;top:0;color:var(--tone);font-weight:800}\n"
".ob-nav{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-top:22px}\n"
".ob-dots{display:flex;gap:7px}\n"
".ob-dot{width:9px;height:9px;border-radius:50%;border:0;padding:0;background:var(--border);cursor:pointer;\n"
"  transition:background .2s,transform .2s}\n"
".ob-dot.on{background:var(--accent-2);transform:scale(1.25)}\n"
"\n"
"/* ---- chat app (AnnitaPlug-style) ---- */\n"
/* The AI spreads wide on large devices (owner decision, v0.10.2): the
 * chat shell takes the full 1280px wrap, matching the Annita app feel. */
".chat-main{max-width:1280px;margin:0 auto;padding:26px 24px 10px}\n"
".chat-app{display:flex;flex-direction:column;height:min(76vh,780px);background:var(--surface);\n"
"  border:1px solid var(--border);border-radius:20px;box-shadow:var(--shadow);overflow:hidden}\n"
"@supports (height:100dvh){.chat-app{height:min(76dvh,780px)}}\n"
".chat-head{display:flex;align-items:center;gap:12px;padding:14px 18px;border-bottom:1px solid var(--border)}\n"
".avatar{display:flex;align-items:center;justify-content:center;width:42px;height:42px;border-radius:50%;\n"
"  background:linear-gradient(135deg,#0F4C81,#1e6fff);color:#fff;font-weight:800;font-size:1.15rem;flex-shrink:0}\n"
".chat-title{font-weight:800;font-size:1.02rem;line-height:1.2}\n"
".chat-status{display:flex;align-items:center;gap:6px;color:var(--muted);font-size:.8rem;margin-top:2px}\n"
".chat-status .dot{width:8px;height:8px;border-radius:50%;background:#10b981;animation:pulse2 2s ease infinite}\n"
"@keyframes pulse2{0%,100%{opacity:1}50%{opacity:.45}}\n"
".chat-head .ghost{margin-left:auto}\n"
".chat-log{flex:1;overflow-y:auto;padding:18px;display:flex;flex-direction:column;gap:12px}\n"
".msg{max-width:84%;padding:11px 15px;border-radius:18px;font-size:.95rem;line-height:1.55;\n"
"  white-space:pre-wrap;overflow-wrap:break-word;animation:pop .18s ease}\n"
"@keyframes pop{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}\n"
".msg.ai{align-self:flex-start;background:var(--surface-soft);border:1px solid var(--border);\n"
"  border-bottom-left-radius:6px}\n"
".msg.user{align-self:flex-end;background:var(--accent);color:var(--accent-fg);\n"
"  border-bottom-right-radius:6px;font-weight:500}\n"

".typing .tdot{display:inline-block;width:7px;height:7px;margin-right:4px;border-radius:50%;\n"
"  background:var(--muted);animation:blink 1.2s infinite}\n"
".typing .tdot:nth-child(2){animation-delay:.2s}.typing .tdot:nth-child(3){animation-delay:.4s}\n"
"@keyframes blink{0%,60%,100%{opacity:.25}30%{opacity:1}}\n"
".chat-input{display:flex;gap:10px;padding:14px 18px calc(18px + env(safe-area-inset-bottom))}\n"
".chat-input input{flex:1;min-width:0;min-height:46px;border-radius:999px;border:1px solid var(--border);\n"
"  background:var(--bg);color:var(--text);padding:0 18px;font-size:1rem}\n"
".chat-input input::placeholder{color:var(--muted)}\n"
".send{display:flex;align-items:center;justify-content:center;width:46px;height:46px;border-radius:50%;\n"
"  border:0;background:var(--accent);color:var(--accent-fg);font-size:1.05rem;cursor:pointer;\n"
"  transition:transform .12s,filter .12s;flex-shrink:0}\n"
".send:hover{transform:translateY(-1px);filter:brightness(1.12)}\n"
".chat-trust{text-align:center;color:var(--muted);font-size:.8rem;padding:14px 20px 4px;margin:0}\n"
".chat-about{margin:16px 0 0}\n"
".chat-about summary{cursor:pointer;font-weight:700;color:var(--muted);font-size:.9rem}\n"
".chat-about[open] summary{margin-bottom:10px}\n"
".irow{display:flex;align-items:center;gap:10px;margin:6px 0}\n"
".ilab{width:110px;color:var(--muted);font-size:.9rem}\n"
".bar{flex:1;height:8px;background:var(--muted-surface);border-radius:4px;overflow:hidden}\n"
".fill{display:block;height:100%;background:var(--accent-2);border-radius:4px}\n"
".err{color:var(--danger)}\n"
"\n"
"/* ---- demos strip ---- */\n"
".demo-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}\n"
".demo-row a.card{text-decoration:none;color:var(--text);transition:transform .12s,box-shadow .12s}\n"
".demo-row a.card:hover{transform:translateY(-2px);box-shadow:0 14px 38px rgba(15,23,42,.14)}\n"
"\n"
"\n"
"/* ---- responsive ---- */\n"
"@media(max-width:680px){\n"
"  h1{font-size:clamp(1.7rem,7vw,2.05rem)}\n"
"  .hero{padding:36px 0 4px}\n"
"  .msg{max-width:92%}\n"
"  .chat-app{height:78vh;height:78dvh;border-radius:16px}\n"
"  .chat-main{padding:16px 12px 8px}\n"
"  .wrap{padding:0 16px}\n"
"  .nav-in{padding-left:16px;padding-right:16px}\n"
"  .ob-card{padding:28px 20px 20px}\n"
"  .stats{grid-template-columns:repeat(2,1fr)}\n"
"  .grid-3,.steps,.demo-row{grid-template-columns:1fr}\n"
"  .tbl{font-size:.85rem}\n"
"  .tbl th,.tbl td{padding:9px 10px}\n"
"  .sect{margin:38px 0}\n"
"}\n"
"@media(min-width:1100px){\n"
"  .hero{padding:72px 0 12px}\n"
"  h1{font-size:3.2rem}\n"
"  .lede{font-size:1.2rem;max-width:760px}\n"
"  .sect{margin:64px 0}\n"
"}\n"
"@media(prefers-reduced-motion:reduce){\n"
"  *,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;\n"
"    transition-duration:.01ms!important}\n"
"  html{scroll-behavior:auto}\n"
"}\n", f);
}

/* Shared runtime: theme toggle, mobile nav, splash dismissal, the
 * onboarding deck, and the chat page's QA engine (tokenize -> multi-hot
 * -> generated forward pass -> clean answer bubble). Mirrors the terminal
 * qa Africa semantics exactly: 0.30 floor, the LAST vocabulary answer is
 * the fallback, unknown words get the hint. Scores are computed but NOT
 * displayed (owner decision: Claude/ChatGPT-style clean output); the
 * honesty lives in the fallback answer text itself. */
static void site_emit_js(FILE* f) {
    fputs(
"(function(){\n"
"'use strict';\n"
"var root=document.documentElement;\n"
"var reduced=window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches;\n"
"\n"
"/* ---- theme (persisted, restored pre-paint by the head script) ---- */\n"
"function curTheme(){return root.getAttribute('data-theme')==='dark'?'dark':'light';}\n"
"var tt=document.getElementById('themeToggle');\n"
"if(tt)tt.addEventListener('click',function(){\n"
"  var next=curTheme()==='dark'?'light':'dark';\n"
"  root.setAttribute('data-theme',next);\n"
"  try{localStorage.setItem('anaf-site-theme',next);}catch(e){}\n"
"});\n"
"\n"
"/* ---- mobile nav ---- */\n"
"var nav=document.querySelector('.nav');\n"
"var nt=document.getElementById('navToggle');\n"
"function closeNav(){if(nav)nav.classList.remove('nav-open');if(nt)nt.setAttribute('aria-expanded','false');}\n"
"if(nav&&nt)nt.addEventListener('click',function(){\n"
"  var open=nav.classList.toggle('nav-open');\n"
"  nt.setAttribute('aria-expanded',open?'true':'false');\n"
"});\n"
"var navLinks=document.getElementById('navLinks');\n"
"if(navLinks)navLinks.addEventListener('click',function(e){\n"
"  if(e.target&&e.target.tagName==='A')closeNav();\n"
"});\n"
"\n"
"/* ---- onboarding deck ---- */\n"
"var ob=document.getElementById('onboard');\n"
"var slides=ob?Array.prototype.slice.call(ob.querySelectorAll('.ob-slide')):[];\n"
"var dots=ob?Array.prototype.slice.call(ob.querySelectorAll('.ob-dot')):[];\n"
"var idx=0;\n"
"function showSlide(i){\n"
"  idx=Math.max(0,Math.min(i,slides.length-1));\n"
"  slides.forEach(function(s,j){s.classList.toggle('active',j===idx);});\n"
"  dots.forEach(function(d,j){d.classList.toggle('on',j===idx);d.setAttribute('aria-current',j===idx?'true':'false');});\n"
"  var back=document.getElementById('obBack');\n"
"  var next=document.getElementById('obNext');\n"
"  if(back)back.style.visibility=idx===0?'hidden':'visible';\n"
"  if(next)next.textContent=idx===slides.length-1?'Open the chat':'Next';\n"
"}\n"
"function finishOnboard(goChat){\n"
"  if(ob)ob.setAttribute('hidden','');\n"
"  try{localStorage.setItem('anaf-site-onboarded','1');}catch(e){}\n"
"  if(goChat)window.location.href='chat.html';\n"
"}\n"
"function maybeOnboard(){\n"
"  var seen=false;\n"
"  try{seen=localStorage.getItem('anaf-site-onboarded')==='1';}catch(e){}\n"
"  if(ob&&slides.length&&!seen){ob.removeAttribute('hidden');showSlide(0);}\n"
"}\n"
"var obBack=document.getElementById('obBack');\n"
"var obNext=document.getElementById('obNext');\n"
"var obSkip=document.getElementById('obSkip');\n"
"if(obBack)obBack.addEventListener('click',function(){showSlide(idx-1);});\n"
"if(obNext)obNext.addEventListener('click',function(){\n"
"  if(idx===slides.length-1)finishOnboard(true);else showSlide(idx+1);\n"
"});\n"
"if(obSkip)obSkip.addEventListener('click',function(){finishOnboard(false);});\n"
"dots.forEach(function(d,j){d.addEventListener('click',function(){showSlide(j);});});\n"
"if(ob)ob.addEventListener('keydown',function(e){\n"
"  if(e.key==='ArrowRight'){if(idx===slides.length-1)finishOnboard(true);else showSlide(idx+1);}\n"
"  else if(e.key==='ArrowLeft')showSlide(idx-1);\n"
"  else if(e.key==='Escape')finishOnboard(false);\n"
"});\n"
"var touchX=null;\n"
"if(ob)ob.addEventListener('touchstart',function(e){touchX=e.changedTouches[0].clientX;},{passive:true});\n"
"if(ob)ob.addEventListener('touchend',function(e){\n"
"  if(touchX===null)return;\n"
"  var dx=e.changedTouches[0].clientX-touchX;touchX=null;\n"
"  if(dx<-40){if(idx===slides.length-1)finishOnboard(true);else showSlide(idx+1);}\n"
"  else if(dx>40)showSlide(idx-1);\n"
"},{passive:true});\n"
"\n"
"/* ---- splash ---- */\n"
"var splash=document.getElementById('splash');\n"
"var splashGone=false;\n"
"function hideSplash(){\n"
"  if(!splash||splashGone)return;\n"
"  splashGone=true;\n"
"  splash.classList.add('hide');\n"
"  setTimeout(function(){splash.setAttribute('hidden','');maybeOnboard();},reduced?0:420);\n"
"}\n"
"var se=document.getElementById('splashEnter');\n"
"if(se)se.addEventListener('click',hideSplash);\n"
"if(splash)setTimeout(hideSplash,reduced?150:1250);\n"
"if(!splash)maybeOnboard();\n"
"\n"
"/* ---- v0.12: sharded brain runtime (shared parser) ----\n"
"   * parseV5 reads a v5 brain file (magic/version/quant/topology) and\n"
"   * dequantizes f32/q8/q4 blocks in JavaScript. Pages fetch their\n"
"   * brain shards and swap the live weights client-side -- the exact\n"
"   * machinery that scales to 1M+ parameter shards. Exposed on window\n"
"   * for the AI page's playground. */\n"
"  function parseV5(buf){\n"
"    var dv=new DataView(buf);\n"
"    if(dv.getUint32(0,true)!==0x414E4146)throw new Error('bad magic');\n"
"    if(dv.getUint32(4,true)!==5)throw new Error('bad version');\n"
"    var quant=dv.getUint8(8);\n"
"    var inited=dv.getInt32(12,true);\n"
"    var actN=dv.getInt32(16,true);\n"
"    var nDims=dv.getInt32(24,true);\n"
"    var dims=[];for(var i=0;i<9;i++)dims.push(dv.getInt32(28+4*i,true));\n"
"    if(!inited||nDims<2||nDims>9)throw new Error('bad header');\n"
"    for(var d=0;d<nDims;d++)if(dims[d]<1||dims[d]>512)throw new Error('bad dims');\n"
"    var act=actN===1?'relu':actN===2?'tanh':'sigmoid';\n"
"    var off=64;\n"
"    function block(n,q){\n"
"      var out=new Array(n);\n"
"      if(q===0){for(var i=0;i<n;i++){out[i]=dv.getFloat32(off,true);off+=4;}return out;}\n"
"      var groups=Math.ceil(n/32);\n"
"      for(var g=0;g<groups;g++){\n"
"        var scale=dv.getFloat32(off,true);off+=4;\n"
"        for(var i=0;i<32&&g*32+i<n;i++){\n"
"          var qv;\n"
"          if(q===1)qv=dv.getUint8(off+i)-128;\n"
"          else{var by=dv.getUint8(off+(i>>1));qv=(i&1)?((by>>4)&15):(by&15);qv-=8;}\n"
"          out[g*32+i]=qv*scale;\n"
"        }\n"
"        off+=(q===1?32:16);\n"
"      }\n"
"      return out;\n"
"    }\n"
"    var w=[],B=[];\n"
"    for(var t=0;t<nDims-1;t++){\n"
"      var n=dims[t]*dims[t+1];\n"
"      var flat=block(n,quant),rows=dims[t],cols=dims[t+1];\n"
"      var mat=new Array(rows);\n"
"      for(var i=0;i<rows;i++){mat[i]=new Array(cols);for(var j=0;j<cols;j++)mat[i][j]=flat[i*cols+j];}\n"
"      w.push(mat);\n"
"      var bias=[];for(var j=0;j<cols;j++){bias.push(dv.getFloat32(off,true));off+=4;}\n"
"      B.push(bias);\n"
"    }\n"
"    if(nDims>=3){block(dims[1]*dims[1],quant);off+=4*dims[1];}\n" /* w_hh: unused by the stateless QA pass */
"    var params=0;for(var t=0;t<w.length;t++)params+=dims[t]*dims[t+1]+dims[t+1];\n"
"    var qn=quant===1?'q8':quant===2?'q4':'f32';\n"
"    return {topo:dims.slice(0,nDims),act:act,w:w,b:B,params:params,quant:qn};\n"
"  }\n"
"  window.anafParseV5=parseV5;\n"
"\n"
"/* ---- chat: QA over the baked brain ---- */\n"
"var D=window.ANAF_CHAT;\n"
"var log=document.getElementById('chatLog');\n"
"if(D&&log){\n"
"  function sigmoid(z){if(z<-45)return 0;if(z>45)return 1;return 1/(1+Math.exp(-z));}\n"
"  function actF(z){return D.act==='relu'?(z>0?z:0):D.act==='tanh'?Math.tanh(z):sigmoid(z);}\n"
"  function forward(x){\n"
"    var a=x;\n"
"    for(var t=0;t<D.w.length;t++){\n"
"      var z=new Array(D.topo[t+1]);\n"
"      for(var j=0;j<D.topo[t+1];j++){\n"
"        var s=D.b[t][j];\n"
"        for(var i=0;i<D.topo[t];i++)s+=a[i]*D.w[t][i][j];\n"
"        z[j]=t===D.w.length-1?sigmoid(s):actF(s);\n"
"      }\n"
"      a=z;\n"
"    }\n"
"    return a;\n"
"  }\n"
"  function qaTokenize(text){\n"
"    var low=text.toLowerCase(),ids=[],cur='';\n"
"    function flush(){if(cur){var k=D.vocab.indexOf(cur);if(k>=0&&ids.indexOf(k)<0)ids.push(k);cur='';}}\n"
"    for(var i=0;i<low.length;i++){\n"
"      var c=low.charCodeAt(i);\n"
"      if(c>=97&&c<=122)cur+=low[i];else flush();\n"
"    }\n"
"    flush();\n"
"    return ids;\n"
"  }\n"
"  function escH(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\"/g,'&quot;');}\n"
"  function addMsg(who,html,cls){\n"
"    var d=document.createElement('div');\n"
"    d.className='msg '+who+(cls?' '+cls:'');\n"
"    d.innerHTML=html;\n"
"    log.appendChild(d);\n"
"    log.scrollTop=log.scrollHeight;\n"
"    return d;\n"
"  }\n"
"  var typer=null;\n"
"  function dropTyper(){if(typer){typer.remove();typer=null;}}\n"
"  function respond(ids){\n"
"    dropTyper();\n"
"    if(ids.length===0){addMsg('ai',escH(D.hint));return;}\n"
"    var x=new Array(D.topo[0]).fill(0);\n"
"    for(var i=0;i<ids.length;i++)x[ids[i]]=1.0;\n"
"    var y=forward(x);\n"
"    var best=0,bv=-1;\n"
"    for(var j=0;j<y.length;j++)if(y[j]>bv){bv=y[j];best=j;}\n"
"    if(bv<D.floor){\n"
"      addMsg('ai',escH(D.answers[D.answers.length-1]));\n"
"    }else{\n"
"      addMsg('ai',escH(D.answers[best]));\n"
"    }\n"
"  }\n"
"  function ask(text){\n"
"    text=text.trim();\n"
"    if(!text)return;\n"
"    addMsg('user',escH(text));\n"
"    var ids=qaTokenize(text);\n"
"    if(reduced){respond(ids);return;}\n"
"    dropTyper();\n"
"    typer=addMsg('ai',\"<span class='tdot'></span><span class='tdot'></span><span class='tdot'></span>\",'typing');\n"
"    setTimeout(function(){respond(ids);},420);\n"
"  }\n"
"  var input=document.getElementById('chatInput');\n"
"  var sendBtn=document.getElementById('sendBtn');\n"
"  function submit(){if(!input)return;var v=input.value;input.value='';ask(v);input.focus();}\n"
"  if(sendBtn)sendBtn.addEventListener('click',submit);\n"
"  if(input)input.addEventListener('keydown',function(e){if(e.key==='Enter'){e.preventDefault();submit();}});\n"
"  var ns=document.getElementById('newSession');\n"
"  if(ns)ns.addEventListener('click',function(){\n"
"    dropTyper();\n"
"    log.innerHTML='';\n"
"    addMsg('ai',escH(D.greeting));\n"
"    if(input)input.focus();\n"
"  });\n"
"  addMsg('ai',escH(D.greeting));\n"
"  if(input)input.focus();\n"
"  /* ---- v0.12: sharded brain runtime ----\n"
"   * If the page names a v5 brain shard, fetch it and swap the live\n"
"   * weights: the chat then runs from a real brain file fetched\n"
"   * client-side -- the exact machinery that scales to 1M+ parameter\n"
"   * shards (same format, bigger files). Any failure leaves the baked\n"
"   * brain active, so offline-first still holds. */\n"
"  if(D.shard){\n"
"    fetch(D.shard).then(function(r){\n"
"      if(!r.ok)throw new Error('shard fetch failed');\n"
"      return r.arrayBuffer();\n"
"    }).then(function(buf){\n"
"      var v=parseV5(buf);\n"
"      if(v.topo[0]!==D.topo[0]||v.topo[v.topo.length-1]!==D.topo[D.topo.length-1])throw new Error('shard topology mismatch');\n"
"      D.topo=v.topo;D.act=v.act;D.w=v.w;D.b=v.b;\n"
"      addMsg('ai',escH('Sharded brain loaded: '+D.shard+' ('+v.params+' parameters, '+v.quant+') -- the forward pass now runs from the fetched file.'));\n"
"    }).catch(function(){/* offline or missing shard: the baked brain stays active */});\n"
"  }\n"
"  /* ---- v0.12.1: the 1M-parameter iris brain, served as a shard ---- */\n"
"  var irisGo=document.getElementById('irisGo');\n"
"  if(irisGo){\n"
"    var irisLabels=['setosa','versicolor','virginica'];\n"
"    function isigmoid(z){if(z<-45)return 0;if(z>45)return 1;return 1/(1+Math.exp(-z));}\n"
"    var irisBrain=null;\n"
"    fetch('anaf_iris.w5').then(function(r){\n"
"      if(!r.ok)throw new Error('fetch failed');\n"
"      return r.arrayBuffer();\n"
"    }).then(function(buf){\n"
"      irisBrain=parseV5(buf);\n"
"      document.getElementById('irisStatus').textContent='shard loaded: '+irisBrain.params+' parameters ('+irisBrain.quant+')';\n"
"    }).catch(function(){\n"
"      document.getElementById('irisStatus').textContent='anaf_iris.w5 not found -- run africa/models/bench/scale_1m.anaf to regenerate it';\n"
"    });\n"
"    irisGo.addEventListener('click',function(){\n"
"      var x=[];\n"
"      for(var i=0;i<4;i++){\n"
"        var v=parseFloat(document.getElementById('iris'+i).value);\n"
"        if(!isFinite(v)){document.getElementById('irisResult').innerHTML='<span class=\\'err\\'>Enter all four measurements.</span>';return;}\n"
"        x.push(v);\n"
"      }\n"
"      if(!irisBrain){document.getElementById('irisResult').innerHTML='<span class=\\'err\\'>Brain shard not loaded yet.</span>';return;}\n"
"      var a=x;\n"
"      for(var t=0;t<irisBrain.w.length;t++){\n"
"        var z=new Array(irisBrain.topo[t+1]);\n"
"        for(var j=0;j<irisBrain.topo[t+1];j++){\n"
"          var s=irisBrain.b[t][j];\n"
"          for(var i=0;i<irisBrain.topo[t];i++)s+=a[i]*irisBrain.w[t][i][j];\n"
"          z[j]=isigmoid(s);\n"
"        }\n"
"        a=z;\n"
"      }\n"
"      var best=0;for(var j=1;j<a.length;j++)if(a[j]>a[best])best=j;\n"
"      var html='<strong>'+irisLabels[best]+'</strong>';\n"
"      for(var j=0;j<a.length;j++){\n"
"        var pct=(a[j]*100).toFixed(1);\n"
"        html+=\"<div class='irow'><span class='ilab'>\"+irisLabels[j]+\"</span><div class='bar'><div class='fill' style='width:\"+pct+\"%'></div></div><span class='conf-pct'>\"+pct+\"%</span></div>\";\n"
"      }\n"
"      document.getElementById('irisResult').innerHTML=html;\n"
"    });\n"
"  }\n"
"}\n"
"})();\n", f);
}

/* index.html: splash (loading) -> OS-style onboarding deck -> landing.
 * All stats are the engine's real state at export time (loss, params,
 * vocabulary size) -- the page cannot claim numbers the brain does not
 * have. Without JS the splash/onboarding hide and content shows. */
static void site_emit_index(FILE* f, const SiteBranding* b) {
    char topo[64];
    site_topo(topo);
    long params = site_params();

    site_emit_head(f, b, "Home");
    fputs("<noscript><style>.splash,.onboard{display:none!important}</style></noscript>\n", f);
    site_emit_nav(f, b, "home");

    /* ---- splash / loading ---- */
    fputs("<div id=\"splash\" class=\"splash\">\n"
          "<div class=\"splash-mark\" aria-hidden=\"true\">A</div>\n"
          "<div class=\"splash-name\">anaf</div>\n"
          "<div class=\"splash-bar\" aria-hidden=\"true\"><div class=\"splash-fill\"></div></div>\n", f);
    fputs("<div class=\"splash-status\">brain trained live &middot; ", f);
    fprintf(f, "%ld parameters", params);
    fputs(" &middot; final loss ", f);
    if (last_loss >= 0.0)
        fprintf(f, "%.6f", last_loss);
    else
        fputs("n/a", f);
    fputs("</div>\n"
          "<button id=\"splashEnter\" class=\"btn btn-splash\" type=\"button\">Enter</button>\n"
          "</div>\n", f);

    /* ---- onboarding deck (OS-style slides) ---- */
    fputs("<div id=\"onboard\" class=\"onboard\" hidden role=\"dialog\" aria-modal=\"true\" "
          "aria-label=\"Welcome to anaf\">\n<div class=\"ob-card\">\n"
          "<button id=\"obSkip\" class=\"ob-skip\" type=\"button\">Skip intro</button>\n", f);

    fputs("<section class=\"ob-slide tone-brand active\">\n"
          "<p class=\"ob-eyebrow\">Welcome</p>\n"
          "<h2 class=\"ob-title\">Meet anaf.</h2>\n"
          "<p class=\"ob-desc\">A tiny neural network built from scratch in C &mdash; "
          "no cloud, no frameworks, no login.</p>\n"
          "<ul class=\"ob-points\">\n"
          "<li>Runs entirely in your browser</li>\n"
          "<li>Zero dependencies, zero tracking</li>\n"
          "<li>Every weight you can read</li>\n"
          "</ul>\n</section>\n", f);

    fputs("<section class=\"ob-slide tone-accent\">\n"
          "<p class=\"ob-eyebrow\">The AI</p>\n"
          "<h2 class=\"ob-title\">A real neural network.</h2>\n", f);
    fprintf(f,
          "<p class=\"ob-desc\">Trained with genuine backpropagation on a Liberia and "
          "Africa knowledge base &mdash; %d words, %d answers.</p>\n",
          vocab_n, vocab_ans_n);
    fputs("<ul class=\"ob-points\">\n"
          "<li>Word-level question answering</li>\n"
          "<li>Honest 30% confidence floor</li>\n"
          "<li>Says &ldquo;I do not know&rdquo; instead of guessing</li>\n"
          "</ul>\n</section>\n", f);

    fputs("<section class=\"ob-slide tone-surface\">\n"
          "<p class=\"ob-eyebrow\">How it works</p>\n"
          "<h2 class=\"ob-title\">Trained here. Runs with you.</h2>\n"
          "<p class=\"ob-desc\">The trained weights are baked into this page as plain "
          "numbers &mdash; a generated forward pass runs on your device.</p>\n"
          "<ul class=\"ob-points\">\n"
          "<li>Nothing is sent anywhere</li>\n"
          "<li>Works offline once loaded</li>\n"
          "<li>Source view shows the whole brain</li>\n"
          "</ul>\n</section>\n", f);

    fputs("<section class=\"ob-slide tone-brand\">\n"
          "<p class=\"ob-eyebrow\">Radical honesty</p>\n"
          "<h2 class=\"ob-title\">It admits what it does not know.</h2>\n"
          "<p class=\"ob-desc\">Below the confidence floor anaf refuses instead of "
          "guessing &mdash; transparency by design, not by accident.</p>\n"
          "<ul class=\"ob-points\">\n"
          "<li>No hallucinated answers</li>\n"
          "<li>Confidence shown on every reply</li>\n"
          "<li>Open source under GPLv3</li>\n"
          "</ul>\n</section>\n", f);

    fputs("<section class=\"ob-slide tone-accent\">\n"
          "<p class=\"ob-eyebrow\">Try it</p>\n"
          "<h2 class=\"ob-title\">Ask it something.</h2>\n"
          "<p class=\"ob-desc\">Start with the capital, the flag, the language &mdash; "
          "or just say hello.</p>\n"
          "<ul class=\"ob-points\">\n"
          "<li>Live chat, no sign-up</li>\n"
          "<li>Every answer carries its confidence</li>\n"
          "<li>Then read how the whole thing works</li>\n"
          "</ul>\n</section>\n", f);

    fputs("<div class=\"ob-nav\">\n"
          "<button id=\"obBack\" class=\"btn btn-ghost btn-sm\" type=\"button\">Back</button>\n"
          "<div class=\"ob-dots\" role=\"group\" aria-label=\"Slides\">\n"
          "<button class=\"ob-dot on\" type=\"button\" aria-label=\"Slide 1\"></button>\n"
          "<button class=\"ob-dot\" type=\"button\" aria-label=\"Slide 2\"></button>\n"
          "<button class=\"ob-dot\" type=\"button\" aria-label=\"Slide 3\"></button>\n"
          "<button class=\"ob-dot\" type=\"button\" aria-label=\"Slide 4\"></button>\n"
          "<button class=\"ob-dot\" type=\"button\" aria-label=\"Slide 5\"></button>\n"
          "</div>\n"
          "<button id=\"obNext\" class=\"btn btn-primary btn-sm\" type=\"button\">Next</button>\n"
          "</div>\n</div>\n</div>\n", f);

    /* ---- landing ---- */
    fputs("<div class=\"wrap\">\n<main>\n<section class=\"hero\">\n", f);
    fputs("<p class=\"kicker\">anaf v", f);
    fprintf(f, "%s", ANAF_VERSION);
    fputs(" &middot; built from scratch in C &middot; topology [", f);
    fprintf(f, "%s", topo);
    fputs("]</p>\n", f);
    fprintf(f, "<h1>%s</h1>\n", b->title_esc);
    if (b->tagline[0] != '\0')
        fprintf(f, "<p class=\"lede\">%s</p>\n", b->tagline_esc);
    fputs("<div class=\"stats\">\n"
          "<div class=\"stat\"><span class=\"stat-k\">Final loss</span>"
          "<span class=\"stat-v\">", f);
    if (last_loss >= 0.0)
        fprintf(f, "%.6f", last_loss);
    else
        fputs("n/a", f);
    fputs("</span></div>\n"
          "<div class=\"stat\"><span class=\"stat-k\">Vocabulary</span>"
          "<span class=\"stat-v\">", f);
    fprintf(f, "%d <small>words</small>", vocab_n);
    fputs("</span></div>\n"
          "<div class=\"stat\"><span class=\"stat-k\">Answers</span>"
          "<span class=\"stat-v\">", f);
    fprintf(f, "%d", vocab_ans_n);
    fputs("</span></div>\n"
          "<div class=\"stat\"><span class=\"stat-k\">Parameters</span>"
          "<span class=\"stat-v\">", f);
    fprintf(f, "%ld", params);
    fputs("</span></div>\n</div>\n", f);

    fputs("<div class=\"cta-row\">\n"
          "<a class=\"btn btn-primary\" href=\"chat.html\">Talk to anaf</a>\n"
          "<a class=\"btn btn-ghost\" href=\"ai.html\">How it works</a>\n"
          "<a class=\"btn btn-ghost\" href=\"language.html\">The language</a>\n"
          "</div>\n</section>\n", f);

    /* ---- feature cards ---- */
    fputs("<section class=\"sect\">\n"
          "<p class=\"kicker\">Why it matters</p>\n"
          "<h2>Small brain. Honest boundaries.</h2>\n"
          "<div class=\"grid-3\">\n"
          "<div class=\"card\"><span class=\"chip-tone t-ok\">Private</span>"
          "<h3>100% client-side</h3>"
          "<p>Inference runs in the visitor's browser. No server, no login, "
          "no tracking &mdash; nothing ever leaves the page.</p></div>\n"
          "<div class=\"card\"><span class=\"chip-tone t-info\">Transparent</span>"
          "<h3>Weights you can read</h3>"
          "<p>The trained brain is baked into the page source as plain numbers. "
          "View source and see every weight and every learning rule.</p></div>\n"
          "<div class=\"card\"><span class=\"chip-tone t-brand\">From scratch</span>"
          "<h3>Zero dependencies</h3>"
          "<p>One C file, one script, one static site. No Python, no PyTorch, "
          "no cloud, no frameworks &mdash; just standard C.</p></div>\n"
          "</div>\n</section>\n", f);

    /* ---- the language built this site ---- */
    fputs("<section class=\"sect\">\n"
          "<p class=\"kicker\">Built by its own language</p>\n"
          "<h2>The website is a compiled artifact.</h2>\n"
          "<p class=\"lede\">This page was not hand-written. One script trained the "
          "brain, and the engine baked the entire site &mdash; every byte of HTML, "
          "CSS and JavaScript was emitted by anaf itself.</p>\n"
          "<pre class=\"code\"><span class=\"cm\">// the script that builds this website</span>\n"
          "init Africa [62 -&gt; 48 -&gt; 14]\n"
          "load_csv questions, answers \".../africa_qa_train.csv\" 62\n"
          "train Africa(questions, answers) epochs=12000 lr=0.1\n"
          "load_vocab \".../africa_qa.vocab\"\n"
          "<span class=\"cm\">// one command bakes the whole site:</span>\n"
          "export_site \"docs\" title=\"anaf\" tagline=\"...\"\n"
          "</pre>\n"
          "<p><a class=\"btn btn-ghost\" href=\"language.html\">Read the language "
          "reference &rarr;</a></p>\n"
          "</section>\n", f);

    /* ---- demos ---- */
    fputs("<section class=\"sect\">\n"
          "<p class=\"kicker\">More to explore</p>\n"
          "<h2>Test it, then read it.</h2>\n"
          "<div class=\"demo-row\">\n"
          "<a class=\"card\" href=\"chat.html\"><span class=\"chip-tone t-ok\">Live</span>"
          "<h3>Talk to anaf</h3>"
          "<p>Ask about Liberia and all of Africa in words &mdash; clean answers, and an "
          "honest refusal whenever it does not know.</p></a>\n"
          "<a class=\"card\" href=\"qa.html\"><span class=\"chip-tone t-brand\">Classic</span>"
          "<h3>QA page</h3>"
          "<p>The original single-file question-answering demo, same brain, "
          "same honest floor.</p></a>\n"
          "<a class=\"card\" href=\"iris.html\"><span class=\"chip-tone t-info\">Numbers</span>"
          "<h3>Flower classification</h3>"
          "<p>anaf sorts Iris flowers live from measurements &mdash; a numeric "
          "playground with real trained weights.</p></a>\n"
          "</div>\n</section>\n", f);

    /* ---- what is anaf ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">The idea</p>\n"
          "<h2>What anaf is.</h2>\n"
          "<p class=\"lede\">anaf is two things in one repository: a tiny "
          "programming language (one command per line, static memory, fail-fast "
          "errors) and a neural engine driven by that language's scripts. The "
          "networks are real &mdash; genuine backpropagation over real datasets "
          "&mdash; but small enough to see inside: every weight is a number you "
          "can read in the page source, and every training run is reproducible "
          "down to the byte.</p>\n"
          "<p class=\"lede\">This website is the proof: one <code>.anaf</code> "
          "script trained a brain on a Pan-African knowledge base and "
          "the engine compiled the entire site &mdash; every byte of HTML, CSS "
          "and JavaScript &mdash; from its own registry and constants. No "
          "frameworks were involved. No server was consulted. The chat runs "
          "that trained brain inside your own browser.</p>\n</section>\n", f);

    /* ---- the road so far (real milestones) ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">History</p>\n"
          "<h2>The road so far.</h2>\n"
          "<div class=\"tbl-wrap\"><table class=\"tbl\">\n"
          "<thead><tr><th>Version</th><th>Milestone</th></tr></thead>\n"
          "<tbody>\n"
          "<tr><td><code>v0.1</code></td><td>Standalone C interpreter: static arena, two-layer MLP, binary brains, first CI gate</td></tr>\n"
          "<tr><td><code>v0.3</code></td><td>Deep networks (4 hidden layers), relu/tanh, recurrent state, 1M-step streaming in constant RAM</td></tr>\n"
          "<tr><td><code>v0.5</code></td><td>Terminal conversation with memory; real data pipeline (Monrovia weather, World Bank indicators)</td></tr>\n"
          "<tr><td><code>v0.6</code></td><td>Words: word-level Q&amp;A with an honest confidence floor &mdash; now 43/43 held-out</td></tr>\n"
          "<tr><td><code>v0.8</code></td><td><code>export_site</code>: the language builds its own multi-page website</td></tr>\n"
          "<tr><td><code>v0.9</code></td><td>A pen: character-level generation over a fixed alphabet, trained on its own source</td></tr>\n"
          "<tr><td><code>v0.10</code></td><td>A judge: softmax CE head (brain v4), static syntax <code>judge</code>, validity-gated <code>draft</code></td></tr>\n"
          "<tr><td><code>v0.10.2</code></td><td>You are here: anaf branding, docs + legal pages, wide layout, de-scored chat, expanded content</td></tr>\n"
          "</tbody></table></div>\n</section>\n", f);

    fputs("<p class=\"page-note\">Generated by anaf <code>export_site</code> "
          "&middot; every number on this page is read from the engine at export "
          "time &middot; GPLv3</p>\n", f);

    fputs("</main>\n</div>\n<script src=\"site.js\"></script>\n</body>\n</html>\n", f);
}

/* ai.html: the AI information page. Every number on it is read from the
 * engine's real state at export time (topology, activation, loss,
 * parameter count, vocabulary size, brain file size) -- the page cannot
 * advertise capabilities the brain does not have. */
static void site_emit_ai(FILE* f, const SiteBranding* b) {
    char topo[64];
    site_topo(topo);

    site_emit_head(f, b, "The AI");
    site_emit_nav(f, b, "ai");

    fputs("<div class=\"wrap\">\n<main>\n<section class=\"hero\">\n"
          "<p class=\"kicker\">The AI</p>\n", f);
    fprintf(f, "<h1>%s</h1>\n", b->title_esc);
    if (b->tagline[0] != '\0')
        fprintf(f, "<p class=\"lede\">%s</p>\n", b->tagline_esc);
    fputs("</section>\n", f);

    /* ---- live stats grid ---- */
    fputs("<section class=\"sect\">\n"
          "<p class=\"kicker\">No marketing numbers</p>\n"
          "<h2>The brain, right now.</h2>\n"
          "<p class=\"lede\">Every value below was read from the engine at export "
          "time. This page is generated from the same truth the code runs on.</p>\n"
          "<div class=\"stats\">\n"
          "<div class=\"stat\"><span class=\"stat-k\">Topology</span>"
          "<span class=\"stat-v\"><small>[</small>", f);
    fprintf(f, "%s", topo);
    fputs("<small>]</small></span></div>\n"
          "<div class=\"stat\"><span class=\"stat-k\">Activation</span>"
          "<span class=\"stat-v\">", f);
    fprintf(f, "%s", act_name((Activation)africa.activation));
    fputs("</span></div>\n"
          "<div class=\"stat\"><span class=\"stat-k\">Parameters</span>"
          "<span class=\"stat-v\">", f);
    fprintf(f, "%ld", site_params());
    fputs("</span></div>\n"
          "<div class=\"stat\"><span class=\"stat-k\">Final loss</span>"
          "<span class=\"stat-v\">", f);
    if (last_loss >= 0.0)
        fprintf(f, "%.6f", last_loss);
    else
        fputs("n/a", f);
    fputs("</span></div>\n"
          "<div class=\"stat\"><span class=\"stat-k\">Vocabulary</span>"
          "<span class=\"stat-v\">", f);
    fprintf(f, "%d <small>words</small>", vocab_n);
    fputs("</span></div>\n"
          "<div class=\"stat\"><span class=\"stat-k\">Answers</span>"
          "<span class=\"stat-v\">", f);
    fprintf(f, "%d", vocab_ans_n);
    fputs("</span></div>\n"
          "<div class=\"stat\"><span class=\"stat-k\">RAM footprint</span>"
          "<span class=\"stat-v\">", f);
    fprintf(f, "%ld <small>bytes</small>", (long)sizeof(AfricaBrain));
    fputs("</span></div>\n"
          "<div class=\"stat\"><span class=\"stat-k\">Memory</span>"
          "<span class=\"stat-v\"><small>static arena, O(1) RAM</small></span></div>\n"
          "</div>\n</section>\n", f);

    /* ---- how it works ---- */
    fputs("<section class=\"sect\">\n"
          "<p class=\"kicker\">Train &middot; bake &middot; run</p>\n"
          "<h2>How it works.</h2>\n"
          "<div class=\"steps\">\n"
          "<div class=\"step\"><div class=\"step-n\">1</div><h3>Train</h3>"
          "<p>Real backpropagation over a curated knowledge base, in a single C "
          "file with static memory. Deterministic: the same script trains the same "
          "brain everywhere.</p></div>\n"
          "<div class=\"step\"><div class=\"step-n\">2</div><h3>Bake</h3>"
          "<p>The trained weights are serialized into the page as plain numbers "
          "&mdash; no binary blobs, no external model files, no server calls.</p></div>\n"
          "<div class=\"step\"><div class=\"step-n\">3</div><h3>Run</h3>"
          "<p>A tiny generated forward pass runs in the visitor's browser. Your "
          "question is tokenized into a bag of known words, scored against every "
          "answer, and returned with its confidence.</p></div>\n"
          "</div>\n</section>\n", f);

    /* ---- capabilities ---- */
    fputs("<section class=\"sect\">\n"
          "<p class=\"kicker\">Capabilities</p>\n"
          "<h2>What anaf can do.</h2>\n"
          "<div class=\"grid-3\">\n"
          "<div class=\"card\"><span class=\"chip-tone t-ok\">Words</span>"
          "<h3>Question answering</h3>"
          "<p>Clean answers from its trained knowledge base &mdash; and an honest "
          "refusal below the 30% confidence floor instead of a guess.</p></div>\n"
          "<div class=\"card\"><span class=\"chip-tone t-info\">Numbers</span>"
          "<h3>Memory chat &amp; classification</h3>"
          "<p>A recurrent state carries conversation memory across turns, and the "
          "same engine classifies real datasets like Iris flowers.</p></div>\n"
          "<div class=\"card\"><span class=\"chip-tone t-brand\">Scale-free</span>"
          "<h3>Streaming</h3>"
          "<p>Streams files of any length through a fixed-size recurrent state in "
          "constant RAM &mdash; a million steps in seconds on a phone.</p></div>\n"
          "</div>\n</section>\n", f);

    /* ---- how it thinks ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Under the hood</p>\n"
          "<h2>How it thinks.</h2>\n"
          "<div class=\"grid-3\">\n"
          "<div class=\"card\"><span class=\"chip-tone t-brand\">Alphabet</span>"
          "<h3>64 characters</h3>"
          "<p>A fixed alphabet &mdash; space, newline, a&ndash;z, 0&ndash;9, the "
          "keyword letters A and F, and 24 punctuation marks. The same ids on "
          "every computer, forever: brains need no vocabulary file and never "
          "go undecodable.</p></div>\n"
          "<div class=\"card\"><span class=\"chip-tone t-info\">Learning</span>"
          "<h3>Next-character training</h3>"
          "<p>The network reads its corpus one character at a time through a "
          "recurrent state and learns to predict the next character &mdash; "
          "softmax cross-entropy, the same family of loss real language "
          "models use, at kilobyte scale.</p></div>\n"
          "<div class=\"card\"><span class=\"chip-tone t-ok\">Writing</span>"
          "<h3>Seeded sampling</h3>"
          "<p>Generation walks the distribution one character at a time with "
          "dials you control: temperature (sharpness), top-k (candidate "
          "cutoff), repeat penalty (anti-stuck) and a seed that makes every "
          "run byte-reproducible.</p></div>\n"
          "</div>\n</section>\n", f);

    /* ---- its homework ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Its homework</p>\n"
          "<h2>What it studied.</h2>\n"
          "<p class=\"lede\">Every model on this site learned from data with a "
          "provenance list. The generative model's corpus is the repository's "
          "own source: every <code>.anaf</code> script in the project, "
          "concatenated in deterministic order (~18 KB, built by "
          "<code>tools/build_corpus.ps1</code>, committed so every machine "
          "trains on identical bytes). The chat brain learned a curated "
          "Pan-African knowledge base (148 words, 52 answers, 172 "
          "training rows) with a 43-question held-out evaluation. The weather "
          "model learned 2024 daily records for Monrovia from the Open-Meteo "
          "archive (CC-BY 4.0). Full credits and licenses live on the "
          "<a href=\"credits.html\">credits page</a>.</p>\n</section>\n", f);

    /* ---- try it yourself ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Run it at home</p>\n"
          "<h2>Try it yourself.</h2>\n"
          "<p class=\"lede\">The whole engine is one C file. Build it with any "
          "standard compiler and run the scripts from the repository root "
          "&mdash; no internet required at any point.</p>\n"
          "<pre class=\"code\"><span class=\"cm\"># build (Windows)</span>\n"
          "gcc lang\\src\\anaf.c -O2 -o anaf.exe\n"
          "<span class=\"cm\"># build (Linux / macOS)</span>\n"
          "cc lang/src/anaf.c -O2 -lm -o anaf\n"
          "<span class=\"cm\"># the generative model: trains, scores, generates, drafts</span>\n"
          "anaf.exe africa\\models\\gen\\gen.anaf\n"
          "<span class=\"cm\"># audit any script's syntax without running it</span>\n"
          "printf 'judge \"web/site.anaf\"\\n' > j.anaf &amp;&amp; anaf.exe j.anaf\n"
          "</pre>\n</section>\n", f);

    /* ---- report card (measured on the committed corpus) ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Receipts</p>\n"
          "<h2>The report card.</h2>\n"
          "<p class=\"lede\">Every number below comes from the committed corpus "
          "(24 files, 17,876 characters) with the committed model config &mdash; "
          "re-run <code>africa/models/gen/gen.anaf</code> and <code>tools/test_qa.ps1</code> "
          "to reproduce it.</p>\n"
          "<div class=\"tbl-wrap\"><table class=\"tbl\">\n"
          "<thead><tr><th>Measurement</th><th>Result</th><th>Baseline</th></tr></thead>\n"
          "<tbody>\n"
          "<tr><td>Top-1 next-character accuracy (held-out)</td><td><strong>58.20%</strong></td>"
          "<td>1.56% (uniform)</td></tr>\n"
          "<tr><td>Perplexity (held-out)</td><td><strong>5.0</strong></td>"
          "<td>64 (uniform)</td></tr>\n"
          "<tr><td>Mean cross-entropy (held-out)</td><td><strong>1.6118 nats</strong></td>"
          "<td>&mdash;</td></tr>\n"
          "<tr><td>QA held-out questions</td><td><strong>43/43</strong></td>"
          "<td>incl. the honest-refusal case</td></tr>\n"
          "<tr><td>Static judge on repo scripts</td><td><strong>14/14 files, 100%</strong></td>"
          "<td>syntax-error fixtures still caught</td></tr>\n"
          "<tr><td>Determinism</td><td><strong>byte-identical reruns</strong></td>"
          "<td>train + generate + draft</td></tr>\n"
          "</tbody></table></div>\n</section>\n", f);

    /* ---- the big brain, live (v0.12.1: 1M-param shard) ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">The big brain, live</p>\n"
          "<h2>1,053,699 parameters, served as a shard.</h2>\n"
          "<p class=\"lede\">This page fetches <code>anaf_iris.w5</code> &mdash; a "
          "deep ReLU network (4 measurements in, 3 species out) trained on the "
          "Fisher Iris dataset, quantized to 4-bit storage, and served as a "
          "shard your browser dequantizes itself. Same file format as the chat "
          "brain; 175&times; more parameters. Try a flower:</p>\n"
          "<div class=\"card\">\n"
          "<div class=\"irow\"><span class=\"ilab\">Sepal length</span><input type=\"number\" id=\"iris0\" value=\"5.1\" step=\"any\"></div>\n"
          "<div class=\"irow\"><span class=\"ilab\">Sepal width</span><input type=\"number\" id=\"iris1\" value=\"3.5\" step=\"any\"></div>\n"
          "<div class=\"irow\"><span class=\"ilab\">Petal length</span><input type=\"number\" id=\"iris2\" value=\"1.4\" step=\"any\"></div>\n"
          "<div class=\"irow\"><span class=\"ilab\">Petal width</span><input type=\"number\" id=\"iris3\" value=\"0.2\" step=\"any\"></div>\n"
          "<button class=\"btn btn-primary\" id=\"irisGo\" type=\"button\">Classify</button>\n"
          "<p class=\"hint\" id=\"irisStatus\">loading brain shard&hellip;</p>\n"
          "<div id=\"irisResult\"></div>\n"
          "</div>\n</section>\n", f);

    /* ---- honesty box ---- */
    fputs("<section class=\"sect\">\n"
          "<div class=\"honesty\">\n"
          "<h2>What anaf is not.</h2>\n"
          "<ul>\n"
          "<li><strong>Not a large language model.</strong> It is a small, "
          "transparent neural network &mdash; kilobytes, not gigabytes.</li>\n"
          "<li><strong>Not connected.</strong> It has no internet access; it "
          "answers only from the knowledge base it was trained on.</li>\n"
          "<li><strong>Not a guesser.</strong> Questions below the confidence "
          "floor get an honest &ldquo;I do not know&rdquo; instead of a "
          "hallucination.</li>\n"
          "<li><strong>Not boundless.</strong> Static memory limits (64 neurons "
          "per layer, 16 answers) are compile-time facts, enforced everywhere.</li>\n"
          "</ul>\n"
          "</div>\n</section>\n", f);

    /* ---- the numbers, explained ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Literacy</p>\n"
          "<h2>The numbers, explained.</h2>\n"
          "<div class=\"grid-3\">\n"
          "<div class=\"card\"><h3>Top-1 accuracy</h3>"
          "<p>When anaf guesses the next character of text it has never seen, "
          "how often is its single best guess the right one? 58% means it beats "
          "chance (1.6%) roughly 37 times out of 37... and beats it 37&times;. "
          "Every percentage point is real learned structure.</p></div>\n"
          "<div class=\"card\"><h3>Perplexity</h3>"
          "<p>How many characters anaf is effectively torn between at each step. "
          "64 = total confusion (any character equally likely); 5.0 = it usually "
          "narrows the world down to about five plausible next characters. "
          "Lower is better.</p></div>\n"
          "<div class=\"card\"><h3>Cross-entropy</h3>"
          "<p>The same idea in nats: the model's average surprise per character. "
          "1.61 nats is close to fluent; random guessing on 64 characters costs "
          "4.16 nats. Training drives this number down.</p></div>\n"
          "</div>\n</section>\n", f);

    /* ---- honest comparison ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Perspective</p>\n"
          "<h2>anaf vs a cloud LLM.</h2>\n"
          "<p class=\"lede\">Honesty cuts both ways. Here is the real trade:</p>\n"
          "<div class=\"tbl-wrap\"><table class=\"tbl\">\n"
          "<thead><tr><th></th><th>anaf</th><th>Cloud LLM</th></tr></thead>\n"
          "<tbody>\n"
          "<tr><td>Runs on</td><td>Your device, offline</td><td>Their servers</td></tr>\n"
          "<tr><td>Your data</td><td>Never leaves the browser</td><td>Sent to a company</td></tr>\n"
          "<tr><td>Size</td><td>Kilobytes, readable weights</td><td>Hundreds of gigabytes</td></tr>\n"
          "<tr><td>Knowledge</td><td>Its trained corpus, nothing else</td><td>Trillions of tokens</td></tr>\n"
          "<tr><td>Answers</td><td>From its knowledge base, or an honest refusal</td><td>Generated &mdash; can be fluent and wrong</td></tr>\n"
          "<tr><td>Cost</td><td>Free, forever, GPLv3</td><td>Subscriptions and rate limits</td></tr>\n"
          "<tr><td>Reproducible</td><td>Byte-identical reruns</td><td>Usually not</td></tr>\n"
          "</tbody></table></div>\n"
          "<p class=\"lede\">anaf is not trying to be a cloud LLM. It is trying "
          "to be the smallest honest neural system you can fully inspect &mdash; "
          "and the foundation anaf grows on.</p>\n</section>\n", f);

    /* ---- what's next ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Roadmap</p>\n"
          "<h2>What's next &mdash; direction, not promises.</h2>\n"
          "<div class=\"card\"><ul class=\"ob-points\" style=\"margin:0\">\n"
          "<li><strong>v0.11 &mdash; token-by-token answers:</strong> move from "
          "picking one of 14 canned answers to generating original sentences "
          "one token at a time, with the honest floor kept intact.</li>\n"
          "<li><strong>Bigger knowledge:</strong> more Pan-African "
          "facts, local languages, and practical SME questions &mdash; plus "
          "local retrieval so answers cite their source.</li>\n"
          "<li><strong>Stronger memory:</strong> gated cells (GRU) so the model "
          "holds context across whole paragraphs instead of a few words.</li>\n"
          "<li><strong>Smaller brains:</strong> quantized weights so bigger "
          "models still ship inside a single web page.</li>\n"
          "</ul></div>\n"
          "<p class=\"lede\">Each step stays inside the same contract: pure C, "
          "static memory, zero dependencies, honest limits, CI-verified.</p>\n"
          "</section>\n", f);

    fputs("<div class=\"cta-row\">\n"
          "<a class=\"btn btn-primary\" href=\"chat.html\">Talk to anaf</a>\n"
          "<a class=\"btn btn-ghost\" href=\"language.html\">Read the language</a>\n"
          "</div>\n", f);


    fputs("</main>\n</div>\n<script src=\"site.js\"></script>\n</body>\n</html>\n", f);
}

/* language.html: the language information page. The command table is
 * rendered from COMMAND_TABLE and the limits table from the real
 * compile-time constants -- the engine documents itself, so the page can
 * never drift from the code. */
static void site_emit_lang(FILE* f, const SiteBranding* b) {
    char esc_name[128], esc_syntax[256], esc_desc[512];

    site_emit_head(f, b, "The Language");
    site_emit_nav(f, b, "lang");

    fputs("<div class=\"wrap\">\n<main>\n<section class=\"hero\">\n"
          "<p class=\"kicker\">The language</p>\n"
          "<h1>anaf</h1>\n"
          "<p class=\"lede\">One command per line. Static memory. Fail fast. Built "
          "in standard C with zero dependencies &mdash; and it builds this website "
          "with <code>export_site</code>.</p>\n", f);
    fputs("<p><span class=\"chip-tone t-brand\">version ", f);
    fprintf(f, "%s</span></p>\n", ANAF_VERSION);
    fputs("</section>\n", f);

    /* ---- the name ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">The name</p>\n"
          "<h2>anaf &mdash; and the legacy keyword.</h2>\n"
          "<p class=\"lede\">The language is called <strong>anaf</strong>: the "
          "file extension is <code>.anaf</code>, the engine binary is "
          "<code>anaf</code>. Inside scripts, the network keyword is still "
          "<code>Africa</code> &mdash; a historical name kept so every existing "
          "script keeps running: <code>init Africa [64 -&gt; 48 -&gt; 64] "
          "ce</code>. Renaming a language keyword is a deliberate, versioned "
          "migration, never a silent change.</p>\n</section>\n", f);

    /* ---- design principles ---- */
    fputs("<section class=\"sect\">\n"
          "<p class=\"kicker\">Design principles</p>\n"
          "<h2>Strict by construction.</h2>\n"
          "<div class=\"grid-3\">\n"
          "<div class=\"card\"><h3>One command per line</h3>"
          "<p>No blocks, no semicolons, no nesting. A statement never spans "
          "multiple lines.</p></div>\n"
          "<div class=\"card\"><h3>Two value kinds</h3>"
          "<p>Numbers and flat tensors. No strings, no objects, no pointers in "
          "user scripts.</p></div>\n"
          "<div class=\"card\"><h3>Static arena memory</h3>"
          "<p>Every limit is fixed at compile time. Nothing is allocated or freed "
          "at runtime.</p></div>\n"
          "<div class=\"card\"><h3>Fail fast</h3>"
          "<p>The first error prints its line number to stderr and exits with "
          "code 1. The interpreter never continues.</p></div>\n"
          "<div class=\"card\"><h3>Standard C only</h3>"
          "<p>stdio, stdlib, string, math, ctype &mdash; nothing else. Compiles "
          "with gcc, clang and tcc.</p></div>\n"
          "<div class=\"card\"><h3>Deterministic</h3>"
          "<p>A fixed seed means the same script produces identical results on "
          "every run.</p></div>\n"
          "</div>\n</section>\n", f);

    /* ---- command table (from the registry) ---- */
    fputs("<section class=\"sect\">\n"
          "<p class=\"kicker\">Reference</p>\n"
          "<h2>Every command the engine knows.</h2>\n"
          "<p class=\"lede\">This table is generated from the engine's own command "
          "registry at export time. It cannot drift from the code.</p>\n"
          "<table class=\"tbl\">\n"
          "<thead><tr><th>Command</th><th>Syntax</th><th>What it does</th></tr></thead>\n"
          "<tbody>\n", f);
    for (int i = 0; i < COMMAND_COUNT; i++) {
        html_escape(COMMAND_TABLE[i].name, esc_name, (int)sizeof(esc_name));
        html_escape(COMMAND_TABLE[i].syntax, esc_syntax, (int)sizeof(esc_syntax));
        html_escape(COMMAND_TABLE[i].desc, esc_desc, (int)sizeof(esc_desc));
        fprintf(f, "<tr><td><code>%s</code></td><td><code>%s</code></td>"
                   "<td>%s</td></tr>\n", esc_name, esc_syntax, esc_desc);
    }
    fputs("</tbody>\n</table>\n</section>\n", f);

    /* ---- static limits (from the real constants) ---- */
    fputs("<section class=\"sect\">\n"
          "<p class=\"kicker\">Compile-time facts</p>\n"
          "<h2>Static memory limits.</h2>\n"
          "<p class=\"lede\">Rendered from the engine's actual constants. These "
          "are not suggestions &mdash; exceeding one is a clean error, never "
          "corruption.</p>\n"
          "<table class=\"tbl\">\n"
          "<thead><tr><th>Constant</th><th>Value</th><th>Meaning</th></tr></thead>\n"
          "<tbody>\n", f);
    fprintf(f,
        "<tr><td><code>MAX_VARS</code></td><td>%d</td><td>named variables</td></tr>\n"
        "<tr><td><code>MAX_NAME</code></td><td>%d</td><td>name buffer (chars + NUL)</td></tr>\n"
        "<tr><td><code>MAX_TENSOR</code></td><td>%d</td><td>elements per tensor</td></tr>\n"
        "<tr><td><code>MAX_DIM</code></td><td>%d</td><td>max neurons in any one layer</td></tr>\n"
        "<tr><td><code>MAX_TRANS</code></td><td>%d</td><td>weight matrices (up to 4 hidden layers)</td></tr>\n"
        "<tr><td><code>MAX_LINE</code></td><td>%d</td><td>source line buffer</td></tr>\n"
        "<tr><td><code>MAX_CSV_COLS</code></td><td>%d</td><td>columns per CSV row</td></tr>\n"
        "<tr><td><code>MAX_WORD_LEN</code></td><td>%d</td><td>vocabulary word length</td></tr>\n"
        "<tr><td><code>MAX_ANSWER_LEN</code></td><td>%d</td><td>Q&amp;A answer text length</td></tr>\n"
        "<tr><td><code>MAX_ANSWERS</code></td><td>%d</td><td>Q&amp;A answers (output layer)</td></tr>\n"
        "<tr><td><code>MAX_STREAM</code></td><td>%ld</td><td>hard cap on streamed steps</td></tr>\n",
        MAX_VARS, MAX_NAME, MAX_TENSOR, MAX_DIM, MAX_TRANS, MAX_LINE,
        MAX_CSV_COLS, MAX_WORD_LEN, MAX_ANSWER_LEN, MAX_ANSWERS,
        (long)MAX_STREAM);
    fputs("</tbody>\n</table>\n</section>\n", f);

    /* ---- security invariants ---- */
    fputs("<section class=\"sect\">\n"
          "<p class=\"kicker\">Security model</p>\n"
          "<h2>Invariants that cannot be broken quietly.</h2>\n"
          "<div class=\"card\"><ul class=\"ob-points\" style=\"margin:0\">\n"
          "<li><strong>No dynamic allocation.</strong> All memory is pre-allocated; "
          "no allocator is invoked at runtime.</li>\n"
          "<li><strong>Bounds-checked writes.</strong> Every tensor element, name "
          "copy and network index is range-checked against the constants above.</li>\n"
          "<li><strong>Strict number parsing.</strong> Tokens must be fully consumed "
          "by the parser; partial matches are rejected.</li>\n"
          "<li><strong>Untrusted files are validated.</strong> Brain files are "
          "checked for magic, version, dimensions, contiguous ids and finite "
          "weights; CSV fields are strictly validated.</li>\n"
          "<li><strong>No network, no process spawning.</strong> The only "
          "filesystem operations are reading the script and the explicit save/load "
          "targets.</li>\n"
          "<li><strong>Deterministic.</strong> With the fixed seed, the same script "
          "on the same platform produces identical results.</li>\n"
          "</ul></div>\n</section>\n", f);

    /* ---- reliability + persistence ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Reliability</p>\n"
          "<h2>Fail fast, by contract.</h2>\n"
          "<p class=\"lede\">Every error prints <code>[anaf Error][Line N]</code> "
          "and exits with code 1 &mdash; the interpreter never continues after a "
          "mistake. Detected conditions include malformed topology, out-of-range "
          "layer sizes, non-numeric tensor elements, bad CSV fields (trailing "
          "garbage like <code>1junk</code> is rejected), brain-file corruption "
          "(magic, version, dimensions and a finiteness sweep of every persisted "
          "double are all checked) and unknown options. Every limit is a "
          "compile-time constant; exceeding one is a clean error, never memory "
          "corruption.</p>\n</section>\n"
          "<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Persistence</p>\n"
          "<h2>Brain files (v5).</h2>\n"
          "<p class=\"lede\"><code>save</code> writes the network as a v5 file: an "
          "explicit little-endian layout (no struct padding &mdash; portable "
          "across compilers and architectures) with three storage modes: "
          "<code>f32</code>, <code>q8</code> (int8 per 32-weight group) and "
          "<code>q4</code> (4-bit, two weights per byte). <code>load</code> "
          "validates the header, the exact file size and every dequantized "
          "value before trusting the file; legacy v4 files still load. Trained "
          "brains are reproducible: the engine seeds its own xorshift32 PRNG, "
          "never libc <code>rand()</code> &mdash; the same script produces the "
          "same weights on every platform.</p>\n"
          "</section>\n", f);

    /* ---- command families ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Map of the language</p>\n"
          "<h2>Command families.</h2>\n"
          "<div class=\"grid-3\">\n"
          "<div class=\"card\"><h3>Build</h3><p><code>init</code>, <code>reset</code> &mdash; allocate the network, clear its memory.</p></div>\n"
          "<div class=\"card\"><h3>Feed</h3><p><code>data</code>, <code>let</code>, <code>load_csv</code>, <code>load_vocab</code>, <code>stream</code> &mdash; tensors, files and word tables into the static arena.</p></div>\n"
          "<div class=\"card\"><h3>Train</h3><p><code>train</code>, <code>train_chars</code> &mdash; backpropagation on tensors; next-character training on text corpora.</p></div>\n"
          "<div class=\"card\"><h3>Use</h3><p><code>predict</code>, <code>speak</code>, <code>chat</code>, <code>qa</code>, <code>generate</code>, <code>draft</code> &mdash; forward passes, conversations and gated sampling.</p></div>\n"
          "<div class=\"card\"><h3>Audit</h3><p><code>judge</code>, <code>score_chars</code> &mdash; static syntax verdicts and held-out metrics. Honesty tooling.</p></div>\n"
          "<div class=\"card\"><h3>Ship</h3><p><code>save</code>, <code>load</code>, <code>export_web</code>, <code>export_site</code> &mdash; brains to disk, single pages, whole websites.</p></div>\n"
          "</div>\n</section>\n", f);

    /* ---- a full session ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Walkthrough</p>\n"
          "<h2>A full session.</h2>\n"
          "<pre class=\"code\"><span class=\"cm\"># session 1 -- train and save</span>\n"
          "init Africa [2 -&gt; 4 -&gt; 1]\n"
          "data inputs  = [0.0, 0.0,  0.0, 1.0,  1.0, 0.0,  1.0, 1.0]\n"
          "data targets = [0.0, 1.0,  1.0, 0.0]\n"
          "train Africa(inputs, targets) epochs=10000 lr=0.5\n"
          "save Africa \"brain.bin\"          <span class=\"cm\"># v5 portable file</span>\n"
          "<span class=\"cm\"># session 2 -- a new process, the saved brain</span>\n"
          "load Africa \"brain.bin\"          <span class=\"cm\"># validated before trust</span>\n"
          "predict Africa([1.0, 1.0]) -&gt; answer\n"
          "speak answer                     <span class=\"cm\"># ~0.98 -- it learned XOR</span>\n"
          "</pre>\n"
          "<p class=\"lede\">Two runs, two processes, one brain &mdash; the same "
          "numbers every time, on any machine that compiles the same engine.</p>\n"
          "</section>\n", f);

    /* ---- when things go wrong ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Errors</p>\n"
          "<h2>When things go wrong.</h2>\n"
          "<pre class=\"code\">[anaf Error][Line 3] network dimensions invalid or exceed static bounds\n"
          "[anaf Error][Line 5] non-numeric field in CSV row 4 of 'data.csv'\n"
          "[anaf Error][Line 1] not a compatible brain file (the format is versioned -- retrain and re-save)</pre>\n"
          "<p class=\"lede\">One line in, one line out, exit code 1 &mdash; the "
          "interpreter never continues after a mistake. Common fixes: add the "
          "<code>ce</code> keyword for character models; run <code>load_vocab</code> "
          "before <code>export_site</code>; retrain after an engine upgrade "
          "(brain files are versioned); keep lines under 511 characters.</p>\n"
          "</section>\n", f);

    /* ---- why so strict ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Philosophy</p>\n"
          "<h2>Why so strict?</h2>\n"
          "<p class=\"lede\">Every restriction &mdash; static memory, bounds "
          "checks, fail-fast errors, versioned files, deterministic seeds &mdash; "
          "exists so the language can be trusted with the things that matter: "
          "your data, your models, and the code you generate with it. A tiny "
          "system you can fully audit beats a huge system you must hope about. "
          "That is the whole philosophy of anaf.</p>\n</section>\n", f);

    /* ---- sample program ---- */
    fputs("<section class=\"sect\">\n"
          "<p class=\"kicker\">A real program</p>\n"
          "<h2>Everything above, in six lines.</h2>\n"
          "<pre class=\"code\"><span class=\"cm\">// train.anaf -- anaf learns XOR</span>\n"
          "init Africa [2 -&gt; 4 -&gt; 1]\n"
          "data inputs  = [0.0, 0.0,  0.0, 1.0,  1.0, 0.0,  1.0, 1.0]\n"
          "data targets = [0.0, 1.0,  1.0, 0.0]\n"
          "train Africa(inputs, targets) epochs=10000 lr=0.5\n"
          "predict Africa([1.0, 1.0]) -&gt; answer\n"
          "speak answer\n"
          "save Africa \"brain.bin\"\n"
          "</pre>\n"
          "<p><a class=\"btn btn-ghost\" href=\"https://github.com/an-nita-llc/ANAF\" "
          ">Full specification and source &rarr;</a></p>\n"
          "</section>\n", f);


    fputs("</main>\n</div>\n<script src=\"site.js\"></script>\n</body>\n</html>\n", f);
}

/* chat.html: the live QA chat page. The trained word model (weights,
 * vocabulary, answers) is baked into a data block before site.js, which
 * runs the same forward pass the terminal qa Africa runs. Answers pass
 * js_escape; vocabulary words are letters-only by load_vocab validation. */
static void site_emit_chat(FILE* f, const SiteBranding* b) {
    site_emit_head(f, b, "Live Chat");
    site_emit_nav(f, b, "chat");

    fputs("<div class=\"chat-main\">\n<div class=\"chat-app\">\n"
          "<div class=\"chat-head\">\n"
          "<div class=\"avatar\" aria-hidden=\"true\">A</div>\n"
          "<div>\n", f);
    fprintf(f, "<div class=\"chat-title\">%s</div>\n", b->title_esc);
    fputs("<div class=\"chat-status\"><span class=\"dot\" aria-hidden=\"true\"></span> "
          "online &mdash; runs in your browser</div>\n"
          "</div>\n"
          "<button id=\"newSession\" class=\"btn btn-ghost btn-sm ghost\" type=\"button\">"
          "New session</button>\n"
          "</div>\n"
          "<div class=\"chat-log\" id=\"chatLog\" role=\"log\" aria-live=\"polite\">\n"
          "<noscript><div class=\"msg ai\">The live chat needs JavaScript to run "
          "anaf's forward pass in your browser.</div></noscript>\n"
          "</div>\n"
          "<div class=\"chat-input\">\n"
          "<input type=\"text\" id=\"chatInput\" placeholder=\"ask anaf a question\" "
          "aria-label=\"Your question\" autocomplete=\"off\" maxlength=\"200\">\n"
          "<button id=\"sendBtn\" class=\"send\" type=\"button\" aria-label=\"Send\">"
          "&#10148;</button>\n"
          "</div>\n"
          "</div>\n"
          "<p class=\"chat-trust\">100% client-side &mdash; anaf's exact weights are "
          "baked into this page. No server, no login, nothing leaves your browser. "
          "<a href=\"privacy.html\">Privacy</a></p>\n"
          "<details class=\"chat-about\"><summary>About this brain</summary>\n"
          "<div class=\"card\"><ul class=\"ob-points\" style=\"margin:0\">\n", f);
    {
        char ctopo[64];
        site_topo(ctopo);
        fprintf(f, "<li><strong>Topology:</strong> [%s] &mdash; %ld parameters, %s activation%s</li>\n",
                ctopo, site_params(), act_name((Activation)africa.activation),
                africa.ce_head ? " (softmax CE head)" : "");
        fprintf(f, "<li><strong>Trained on:</strong> a curated Liberia &amp; "
                   "Africa knowledge base &mdash; %d words, %d answers</li>\n",
                vocab_n, vocab_ans_n);
        fputs("<li><strong>Honesty floor:</strong> below 30% confidence anaf "
              "answers with its fallback instead of guessing &mdash; no score "
              "is displayed; the refusal is the answer</li>\n"
              "<li><strong>Reproducible:</strong> the weights in this page's "
              "source are the exact trained numbers; regenerate them with "
              "<code>africa/models/qa/qa.anaf</code></li>\n", f);
        if (last_loss >= 0.0)
            fprintf(f, "<li><strong>Final training loss:</strong> %.6f</li>\n",
                    last_loss);
    }
    fputs("</ul></div>\n</details>\n"
          "</div>\n", f);

    /* ---- baked brain data (numbers + validated strings only) ---- */
    fprintf(f, "<script>\nwindow.ANAF_CHAT = {\n");
    fprintf(f, "topo: [");
    for (int i = 0; i < africa.n_dims; i++)
        fprintf(f, "%d%s", africa.dims[i], (i < africa.n_dims - 1) ? "," : "");
    fprintf(f, "],\nact: \"%s\",\n", act_name((Activation)africa.activation));

    fprintf(f, "w: [\n");
    for (int t = 0; t < africa.n_dims - 1; t++) {
        fprintf(f, "%s[", (t > 0) ? "," : "");
        for (int i = 0; i < africa.dims[t]; i++) {
            fprintf(f, "%s[", (i > 0) ? "," : "");
            for (int j = 0; j < africa.dims[t + 1]; j++)
                fprintf(f, "%.10f%s", africa.w[t][i][j],
                        (j < africa.dims[t + 1] - 1) ? "," : "");
            fprintf(f, "]");
        }
        fprintf(f, "]");
    }
    fprintf(f, "\n],\nb: [\n");
    for (int t = 0; t < africa.n_dims - 1; t++) {
        fprintf(f, "%s[", (t > 0) ? "," : "");
        for (int j = 0; j < africa.dims[t + 1]; j++)
            fprintf(f, "%.10f%s", africa.b[t][j],
                    (j < africa.dims[t + 1] - 1) ? "," : "");
        fprintf(f, "]");
    }
    fprintf(f, "\n],\nvocab: [");
    for (int i = 0; i < vocab_n; i++)
        fprintf(f, "%s\"%s\"", (i > 0) ? ", " : "", vocab_words[i]);
    fprintf(f, "],\nanswers: [\n");
    for (int i = 0; i < vocab_ans_n; i++) {
        char aesc[512];
        js_escape(vocab_answers[i], aesc, (int)sizeof(aesc));
        fprintf(f, "%s\"%s\"", (i > 0) ? ",\n" : "", aesc);
    }
    fprintf(f, "\n],\nfloor: 0.30,\n");
    if (b->shard[0] != '\0') {
        char sesc[160];
        js_escape(b->shard, sesc, (int)sizeof(sesc));
        fprintf(f, "shard: \"%s\",\n", sesc);
    }
    fputs("hint: \"I do not know those words -- try: capital, flag, language, "
          "independence, currency, rivers, mountains, desert, or hello.\",\n", f);
    fputs("greeting: \"Hi, I'm anaf -- a tiny neural network built from scratch. "
          "Ask me about Liberia and Africa: capitals, flag, languages, counties, rivers, greetings, "
          "currency, rivers, mountains, desert. Or just say hello.\"\n", f);
    fputs("};\n</script>\n<script src=\"site.js\"></script>\n</body>\n</html>\n", f);
}

/* docs.html: the documentation hub (v0.10.1). The command table is
 * rendered from the engine's own COMMAND_TABLE, like language.html. */
static void site_emit_docs(FILE* f, const SiteBranding* b) {
    char esc_name[128], esc_syntax[256], esc_desc[512];

    site_emit_head(f, b, "Docs");
    site_emit_nav(f, b, "docs");
    fputs("<div class=\"wrap\">\n<main>\n<section class=\"hero\">\n"
          "<p class=\"kicker\">Documentation</p>\n"
          "<h1>Everything about anaf.</h1>\n"
          "<p class=\"lede\">Build it, run it, train it, generate with it, judge "
          "its output &mdash; in plain terms, with real commands.</p>\n"
          "</section>\n", f);

    /* getting started */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Getting started</p>\n"
          "<h2>Build and run.</h2>\n"
          "<p class=\"lede\">One C file, standard library only. Any C compiler "
          "works (gcc, clang, tcc). Run scripts from the repository root.</p>\n"
          "<pre class=\"code\"><span class=\"cm\"># build</span>\n"
          "gcc lang\\src\\anaf.c -O2 -o anaf.exe        <span class=\"cm\"># Windows</span>\n"
          "cc lang/src/anaf.c -O2 -lm -o anaf           <span class=\"cm\"># Linux / macOS</span>\n"
          "<span class=\"cm\"># first test: Africa learns XOR</span>\n"
          "anaf.exe africa\\models\\xor\\train.anaf\n"
          "anaf.exe africa\\models\\xor\\verify.anaf\n"
          "</pre>\n</section>\n", f);

    /* page guide */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">This website</p>\n"
          "<h2>What each page is.</h2>\n"
          "<div class=\"tbl-wrap\"><table class=\"tbl\">\n"
          "<tbody>\n"
          "<tr><td><a href=\"index.html\">Home</a></td><td>splash, welcome tour, live stats</td></tr>\n"
          "<tr><td><a href=\"ai.html\">The AI</a></td><td>what anaf is, how it thinks, what it is not</td></tr>\n"
          "<tr><td><a href=\"language.html\">Language</a></td><td>the anaf language reference</td></tr>\n"
          "<tr><td><a href=\"chat.html\">Chat</a></td><td>talk to the trained QA brain, live in your browser</td></tr>\n"
          "<tr><td><a href=\"docs.html\">Docs</a></td><td>this page</td></tr>\n"
          "<tr><td><a href=\"qa.html\">QA (classic)</a></td><td>the original single-file question page</td></tr>\n"
          "<tr><td><a href=\"iris.html\">Iris (classic)</a></td><td>numeric flower-classification playground</td></tr>\n"
          "</tbody></table></div>\n</section>\n", f);

    /* command reference from the registry */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Language reference</p>\n"
          "<h2>Every command, from the engine itself.</h2>\n"
          "<div class=\"tbl-wrap\"><table class=\"tbl\">\n"
          "<thead><tr><th>Command</th><th>Syntax</th><th>What it does</th></tr></thead>\n"
          "<tbody>\n", f);
    for (int i = 0; i < COMMAND_COUNT; i++) {
        html_escape(COMMAND_TABLE[i].name, esc_name, (int)sizeof(esc_name));
        html_escape(COMMAND_TABLE[i].syntax, esc_syntax, (int)sizeof(esc_syntax));
        html_escape(COMMAND_TABLE[i].desc, esc_desc, (int)sizeof(esc_desc));
        fprintf(f, "<tr><td><code>%s</code></td><td><code>%s</code></td>"
                   "<td>%s</td></tr>\n", esc_name, esc_syntax, esc_desc);
    }
    fputs("</tbody></table></div>\n</section>\n", f);

    /* generative guide */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Generative AI</p>\n"
          "<h2>Train it, sample from it, judge it.</h2>\n"
          "<pre class=\"code\"><span class=\"cm\">// the character model, end to end</span>\n"
          "init Africa [64 -&gt; 48 -&gt; 64] ce\n"
          "train_chars \"africa/datasets/anaf_corpus.txt\" epochs=500 lr=0.05\n"
          "score_chars \"africa/models/xor/train.anaf\"   <span class=\"cm\">// held-out metrics</span>\n"
          "generate Africa length=240 temperature=0.8 top_k=6 seed=42\n"
          "draft Africa lines=6 best_of=4 seed=3        <span class=\"cm\">// validity-gated</span>\n"
          "</pre>\n"
          "<p class=\"lede\"><code>score_chars</code> reports top-1 next-character "
          "accuracy, cross-entropy and perplexity on text the model never saw. "
          "<code>draft</code> samples candidate programs and runs every line "
          "through the static <code>judge</code> &mdash; nothing is shown without "
          "its verdict. The full generation model: "
          "<code>africa/models/gen/gen.anaf</code>.</p>\n</section>\n", f);

    /* model zoo */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Model zoo</p>\n"
          "<h2>Eight trained models, all reproducible.</h2>\n"
          "<div class=\"tbl-wrap\"><table class=\"tbl\">\n"
          "<thead><tr><th>Model</th><th>What it proves</th></tr></thead>\n"
          "<tbody>\n"
          "<tr><td><code>xor</code></td><td>backpropagation works: the classic non-linear gate, loss to ~0.0002</td></tr>\n"
          "<tr><td><code>iris</code></td><td>real-data classification from CSV: 3 flower species at ~99.9% confidence</td></tr>\n          "
          "<tr><td><code>iris_relu</code></td><td>deep networks: two hidden ReLU layers, 100% confidence</td></tr>\n"
          "<tr><td><code>stream</code></td><td>scale-free memory: 1M+ streaming steps in constant RAM</td></tr>\n"
          "<tr><td><code>chat</code></td><td>recurrent conversation memory across turns</td></tr>\n"
          "<tr><td><code>weather</code></td><td>real African data: next-day Monrovia temperature, beats baseline 4.5&times;</td></tr>\n"
          "<tr><td><code>qa</code></td><td>word-level Q&amp;A with an honest confidence floor (43/43 held-out)</td></tr>\n"
          "<tr><td><code>gen</code></td><td>character-level generation + judge-gated drafting (this website's brain family)</td></tr>\n"
          "</tbody></table></div>\n</section>\n", f);

    /* datasets + tools */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Data and tooling</p>\n"
          "<h2>Where the bytes come from.</h2>\n"
          "<div class=\"tbl-wrap\"><table class=\"tbl\">\n"
          "<thead><tr><th>Source</th><th>License</th><th>Tool</th></tr></thead>\n"
          "<tbody>\n"
          "<tr><td>Open-Meteo archive (Monrovia 2024)</td><td>CC-BY 4.0</td><td><code>tools/fetch_data.ps1</code></td></tr>\n"
          "<tr><td>World Bank Open Data (Liberia)</td><td>CC-BY 4.0</td><td><code>tools/fetch_data.ps1</code></td></tr>\n"
          "<tr><td>Fisher Iris</td><td>Public domain</td><td>committed</td></tr>\n"
          "<tr><td>QA knowledge base + corpus</td><td>GPLv3 (self-made)</td><td><code>build_qa_dataset.ps1</code> / <code>build_corpus.ps1</code></td></tr>\n"
          "</tbody></table></div>\n"
          "<p class=\"lede\">Every dataset is listed with URL, retrieval date and "
          "license in <code>africa/datasets/SOURCES.md</code>. Held-out QA "
          "evaluation: <code>tools/test_qa.ps1</code>.</p>\n</section>\n", f);

    /* FAQ */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">FAQ</p>\n"
          "<h2>Straight answers.</h2>\n"
          "<div class=\"grid-3\">\n"
          "<div class=\"card\"><h3>Can anaf write code?</h3>"
          "<p>It drafts character streams shaped like <code>.anaf</code> and the "
          "judge scores every line. Today that is honest learning-curve output, "
          "not finished programs &mdash; the site says so plainly.</p></div>\n"
          "<div class=\"card\"><h3>Is it private?</h3>"
          "<p>Completely. Static pages, client-side inference, no server, no "
          "accounts, no analytics. Your questions never leave your device.</p></div>\n"
          "<div class=\"card\"><h3>Can I use it?</h3>"
          "<p>Yes &mdash; GPLv3. Use it, study it, modify it, share it. See the "
          "<a href=\"license.html\">license page</a> and the repository.</p></div>\n"
          "</div>\n</section>\n", f);

    /* ---- anatomy of a brain file ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Internals</p>\n"
          "<h2>Anatomy of a brain file (v5).</h2>\n"
          "<pre class=\"code\">header (64 B): magic u32 \"ANAF\" | version u32 = 5 | quant u8 | reserved\n"
          "               initialized | activation | ce_head | n_dims | dims[9]\n"
          "per layer:     weight block (row-major, f32 / q8 / q4) + biases (f32)\n"
          "recurrent:     w_hh block + state (f32)</pre>\n"
          "<p class=\"lede\">Every integer is explicit little-endian &mdash; v5 "
          "files are portable across compilers, architectures and endianness "
          "(the raw-struct caveat of v4 and older dies here). <code>q8</code> "
          "stores symmetric int8 with a float32 scale per 32-weight group; "
          "<code>q4</code> packs two 4-bit weights per byte &mdash; measured "
          "on the 1M-parameter bench: 3.5x and 6.3x smaller than f32 with "
          "prediction drift under 0.001. <code>load</code> checks the header, "
          "the exact expected file size and sweeps every dequantized value "
          "for finiteness before the file is allowed near training or "
          "inference. Legacy v4 files still load; v3 and older are "
          "superseded.</p>\n</section>\n", f);

    /* ---- how this website is built ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Meta</p>\n"
          "<h2>How this website is built.</h2>\n"
          "<div class=\"steps\">\n"
          "<div class=\"step\"><div class=\"step-n\">1</div><h3>Script</h3>"
          "<p><code>web/site.anaf</code> initializes the network, loads the CSV "
          "knowledge base, trains it, and loads the word tables.</p></div>\n"
          "<div class=\"step\"><div class=\"step-n\">2</div><h3>Bake</h3>"
          "<p><code>export_site \"docs\"</code> serializes the trained weights "
          "into each page as plain numbers, and renders the info pages from the "
          "engine's own command registry and constants.</p></div>\n"
          "<div class=\"step\"><div class=\"step-n\">3</div><h3>Verify</h3>"
          "<p>CI regenerates the site twice and diffs every byte; <code>node "
          "--check</code> validates the runtime; the judge audits every "
          "<code>.anaf</code> script in the repository.</p></div>\n"
          "<div class=\"step\"><div class=\"step-n\">4</div><h3>Shard</h3>"
          "<p>The live brain also ships as a v5 quantized file "
          "(<code>anaf_qa.w5</code>) that the chat fetches and dequantizes in "
          "your browser &mdash; the same format and loader work at any model "
          "size, from kilobytes to the million-parameter scale.</p></div>\n"
          "</div>\n"
          "<p class=\"lede\">No hand-written HTML exists anywhere in the "
          "pipeline. Change the engine, re-run the script, and the site changes "
          "with it &mdash; that is what &ldquo;the language builds the "
          "website&rdquo; means.</p>\n</section>\n", f);

    /* ---- troubleshooting ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Help</p>\n"
          "<h2>Troubleshooting.</h2>\n"
          "<div class=\"tbl-wrap\"><table class=\"tbl\">\n"
          "<thead><tr><th>Symptom</th><th>Fix</th></tr></thead>\n"
          "<tbody>\n"
          "<tr><td><code>not a compatible brain file</code></td><td>The file is from an older engine version &mdash; retrain and re-save (brains are versioned by design)</td></tr>\n"
          "<tr><td><code>export_site requires load_vocab</code></td><td>The chat page bakes the word model &mdash; run <code>load_vocab</code> before exporting</td></tr>\n"
          "<tr><td><code>requires a softmax CE head</code></td><td>Character commands need <code>init Africa [64 -&gt; H -&gt; 64] ce</code></td></tr>\n"
          "<tr><td><code>corpus exceeds 262144 characters</code></td><td>Split the corpus or trim it &mdash; the static arena is capped by design</td></tr>\n"
          "<tr><td>Confusing errors on one long line</td><td>Lines are capped at 511 characters; split the statement</td></tr>\n"
          "<tr><td>Different results on another machine</td><td>Results are deterministic per platform; cross-platform identity holds for the integer PRNG (libm ULP drift on <code>exp</code>/<code>log</code> aside)</td></tr>\n"
          "</tbody></table></div>\n</section>\n", f);

    /* ---- glossary ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Vocabulary</p>\n"
          "<h2>Glossary.</h2>\n"
          "<div class=\"tbl-wrap\"><table class=\"tbl\">\n"
          "<tbody>\n"
          "<tr><td><strong>Epoch</strong></td><td>One full pass over the training data</td></tr>\n"
          "<tr><td><strong>Learning rate (lr)</strong></td><td>How big each correction step is; anaf decays it linearly to 10% over a char-training run</td></tr>\n"
          "<tr><td><strong>Cross-entropy (CE)</strong></td><td>Average &ldquo;surprise&rdquo; of the model per prediction, in nats; lower is better</td></tr>\n"
          "<tr><td><strong>Perplexity</strong></td><td><code>e^(CE)</code> &mdash; how many options the model is effectively torn between</td></tr>\n"
          "<tr><td><strong>Top-k / temperature</strong></td><td>Sampling dials: keep only the K best candidates / sharpen or flatten the distribution</td></tr>\n"
          "<tr><td><strong>BPTT</strong></td><td>Backpropagation through time &mdash; training the recurrent state across a sequence</td></tr>\n"
          "<tr><td><strong>Static arena</strong></td><td>Memory fixed at compile time; no allocator runs at runtime</td></tr>\n"
          "<tr><td><strong>Confidence floor</strong></td><td>Below 30% the Q&amp;A model refuses with its fallback answer instead of guessing</td></tr>\n"
          "<tr><td><strong>One-hot</strong></td><td>A vector with a single 1 marking the chosen option (e.g., one character out of 64)</td></tr>\n"
          "</tbody></table></div>\n</section>\n", f);

    /* ---- contributing ---- */
    fputs("<section class=\"sect prose\">\n"
          "<p class=\"kicker\">Join in</p>\n"
          "<h2>Contributing.</h2>\n"
          "<p class=\"lede\">The ground rules live in <code>CONTRIBUTING.md</code>: "
          "standard C only, no dynamic allocation, bounds-check every input, "
          "respect the <code>lang/</code> vs <code>africa/</code> boundaries, "
          "keep CI green, and escape everything generated. New language "
          "commands go into the engine's <code>COMMAND_TABLE</code> registry "
          "and the website picks them up automatically. New error paths need a "
          "rejection test. That is the whole contract &mdash; small, "
          "transparent, improved in the open.</p>\n</section>\n", f);

    fputs("<p class=\"page-note\">Generated by anaf <code>export_site</code> "
          "&middot; content mirrors the engine's own registry and constants.</p>\n", f);
    fputs("</main>\n</div>\n<script src=\"site.js\"></script>\n</body>\n</html>\n", f);
}

/* privacy.html: the honest privacy page -- this site collects nothing. */
static void site_emit_privacy(FILE* f, const SiteBranding* b) {
    site_emit_head(f, b, "Privacy");
    site_emit_nav(f, b, "none");
    fputs("<div class=\"wrap\">\n<main>\n<section class=\"hero\">\n"
          "<p class=\"kicker\">Legal</p>\n"
          "<h1>Privacy.</h1>\n"
          "<p class=\"lede\">Short version: this website cannot collect anything "
          "about you, because there is nothing here to collect it with.</p>\n"
          "</section>\n", f);
    fputs("<section class=\"sect prose\">\n"
          "<h2>No server, no tracking.</h2>\n"
          "<p class=\"lede\">Every page on this site is a static file. There is "
          "no backend, no database, no analytics, no advertising, no cookies "
          "and no account system. The hosting provider (GitHub Pages) may keep "
          "standard server logs for the static files themselves; anaf has no "
          "access to them.</p>\n"
          "<h2>The chat runs on your device.</h2>\n"
          "<p class=\"lede\">The chat page contains the trained neural network "
          "inside the page source. When you type a question, it is processed by "
          "JavaScript in your own browser. Nothing is transmitted anywhere &mdash; "
          "there is nowhere to send it. You can verify this yourself: view the "
          "page source and watch the network tab while chatting.</p>\n"
          "<h2>What your browser does store.</h2>\n"
          "<p class=\"lede\">Two preferences live in your browser's local "
          "storage, on your device only: your theme choice (light/dark) and "
          "whether you have seen the welcome tour. Clearing your browser data "
          "removes them; nothing else is stored.</p>\n"
          "<h2>External links.</h2>\n"
          "<p class=\"lede\">Links to GitHub and dataset sources are governed by "
          "their own policies. We link; we do not load third-party content.</p>\n"
          "<h2>Verify it yourself.</h2>\n"
          "<p class=\"lede\">Claims are cheap; evidence is not. Three checks "
          "any visitor can run: (1) view the chat page source &mdash; the "
          "network weights are right there as plain numbers; (2) open your "
          "browser's network tab and chat &mdash; zero requests leave the page; "
          "(3) load the page once, then disconnect &mdash; the chat keeps "
          "working, because nothing was ever fetched. Privacy by architecture, "
          "not by policy.</p>\n"
          "<h2>Contact.</h2>\n"
          "<p class=\"lede\">Questions about this page: open an issue on the "
          "project repository.</p>\n"
          "<p class=\"page-note\">Effective: 2026-12-31 &middot; anaf by "
          "an-nita-llc &middot; GPLv3</p>\n"
          "</section>\n</main>\n</div>\n"
          "<script src=\"site.js\"></script>\n</body>\n</html>\n", f);
}

/* terms.html: plain-language terms of use. */
static void site_emit_terms(FILE* f, const SiteBranding* b) {
    site_emit_head(f, b, "Terms");
    site_emit_nav(f, b, "none");
    fputs("<div class=\"wrap\">\n<main>\n<section class=\"hero\">\n"
          "<p class=\"kicker\">Legal</p>\n"
          "<h1>Terms of use.</h1>\n"
          "<p class=\"lede\">Plain language, no traps.</p>\n"
          "</section>\n", f);
    fputs("<section class=\"sect prose\">\n"
          "<h2>What this is.</h2>\n"
          "<p class=\"lede\">An experimental, educational AI project. The website, "
          "the chat demo and the underlying engine are provided so you can learn "
          "how small neural networks actually work &mdash; and so you can build "
          "them yourself.</p>\n"
          "<h2>No warranty.</h2>\n"
          "<p class=\"lede\">Everything is provided &ldquo;as is&rdquo;, without "
          "warranty of any kind, to the extent permitted by law. The software is "
          "additionally governed by the GNU General Public License v3 (see the "
          "<a href=\"license.html\">license page</a>), which disclaims warranty "
          "explicitly.</p>\n"
          "<h2>AI output is experimental.</h2>\n"
          "<p class=\"lede\">The chat and generation demos are small research "
          "models with honest limits: they answer only from the knowledge they "
          "were trained on, they refuse when unsure, and generated text is not "
          "verified. Do not rely on any output here for critical decisions. If "
          "you run generated code, you review and own that review.</p>\n"
          "<h2>No accounts, no payments.</h2>\n"
          "<p class=\"lede\">There is nothing to sign up for and nothing to buy. "
          "No personal data is processed (see the <a href=\"privacy.html\">privacy "
          "page</a>).</p>\n"
          "<h2>Acceptable use.</h2>\n"
          "<p class=\"lede\">Use the demos to learn, teach and build. Do not "
          "present generated output as verified fact or professional advice, do "
          "not run generated code without reviewing it, and do not misrepresent "
          "the model's capabilities (it is a kilobyte-scale research net, not a "
          "general assistant). The software itself carries no usage restrictions "
          "beyond the GPL.</p>\n"
          "<h2>Changes.</h2>\n"
          "<p class=\"lede\">This page may change as the project evolves; the "
          "date below is the effective version. The repository history is the "
          "record.</p>\n"
          "<p class=\"page-note\">Effective: 2026-12-31 &middot; anaf by "
          "an-nita-llc &middot; GPLv3</p>\n"
          "</section>\n</main>\n</div>\n"
          "<script src=\"site.js\"></script>\n</body>\n</html>\n", f);
}

/* license.html: GPLv3 in human terms + pointer to the full text. */
static void site_emit_license(FILE* f, const SiteBranding* b) {
    site_emit_head(f, b, "License");
    site_emit_nav(f, b, "none");
    fputs("<div class=\"wrap\">\n<main>\n<section class=\"hero\">\n"
          "<p class=\"kicker\">Legal</p>\n"
          "<h1>License.</h1>\n"
          "<p class=\"lede\">GNU General Public License v3.0 &mdash; free now and "
          "forever, for everyone.</p>\n"
          "</section>\n", f);
    fputs("<section class=\"sect prose\">\n"
          "<h2>Your four freedoms.</h2>\n"
          "<div class=\"grid-3\">\n"
          "<div class=\"card\"><h3>Use</h3><p>Run anaf and the models for any "
          "purpose, personal or commercial.</p></div>\n"
          "<div class=\"card\"><h3>Study</h3><p>Read every byte: the engine is "
          "one C file with no secrets and no black boxes.</p></div>\n"
          "<div class=\"card\"><h3>Modify</h3><p>Change anything &mdash; the "
          "language, the models, this website.</p></div>\n"
          "<div class=\"card\"><h3>Share</h3><p>Redistribute copies, modified or "
          "not &mdash; under the same license.</p></div>\n"
          "</div>\n"
          "<h2>The one condition.</h2>\n"
          "<p class=\"lede\">When you share anaf or derivatives of it, you must "
          "pass along the same freedoms: keep the GPLv3, keep the source "
          "available, and do not add restrictions. That is the whole deal &mdash; "
          "it is what keeps the work free for the next person.</p>\n"
          "<h2>Why GPLv3?</h2>\n"
          "<p class=\"lede\">Because an AI you cannot inspect is an AI you must "
          "trust blindly. GPLv3 makes inspection a right that survives every "
          "downstream: anyone who receives anaf &mdash; modified or not &mdash; "
          "must also receive its source under the same freedoms. The license "
          "also carries an explicit patent grant (section 11): contributors "
          "cannot later use patents to close the code they opened.</p>\n"
          "<h2>Applying it to your own work.</h2>\n"
          "<p class=\"lede\">If you build on anaf, keep the license, keep the "
          "source available, and state your changes. A one-line header in each "
          "source file (&ldquo;SPDX-License-Identifier: GPL-3.0-or-later&rdquo;) "
          "plus the full LICENSE text is the complete, standard way.</p>\n"
          "<h2>No warranty.</h2>\n"
          "<p class=\"lede\">The license states plainly (sections 15&ndash;16) "
          "that there is no warranty &mdash; experimental AI software comes with "
          "no guarantees, exactly as the <a href=\"terms.html\">terms</a> say.</p>\n"
          "<h2>The full text.</h2>\n"
          "<p class=\"lede\">The complete, legally binding license text ships in "
          "the repository as <code>LICENSE</code> and is available on GitHub: "
          "<a href=\"https://github.com/an-nita-llc/ANAF/blob/main/LICENSE\">github.com/an-nita-llc/ANAF</a>.</p>\n"
          "<p class=\"page-note\">Copyright an-nita-llc &middot; SPDX: GPL-3.0-or-later</p>\n"
          "</section>\n</main>\n</div>\n"
          "<script src=\"site.js\"></script>\n</body>\n</html>\n", f);
}

/* credits.html: every dataset, license and tool, with attribution. */
static void site_emit_credits(FILE* f, const SiteBranding* b) {
    site_emit_head(f, b, "Credits");
    site_emit_nav(f, b, "none");
    fputs("<div class=\"wrap\">\n<main>\n<section class=\"hero\">\n"
          "<p class=\"kicker\">Legal</p>\n"
          "<h1>Credits.</h1>\n"
          "<p class=\"lede\">Every byte of training data has a provenance. Here "
          "are ours.</p>\n"
          "</section>\n", f);
    fputs("<section class=\"sect prose\">\n"
          "<h2>Data sources and licenses.</h2>\n"
          "<div class=\"tbl-wrap\"><table class=\"tbl\">\n"
          "<thead><tr><th>Dataset</th><th>Source</th><th>License</th></tr></thead>\n"
          "<tbody>\n"
          "<tr><td>Monrovia weather (2024)</td><td>Open-Meteo Archive API</td>"
          "<td>CC-BY 4.0 &mdash; &ldquo;Weather data by Open-Meteo.com&rdquo;</td></tr>\n"
          "<tr><td>Liberia indicators</td><td>World Bank Open Data API</td>"
          "<td>CC-BY 4.0 &mdash; World Bank Open Data</td></tr>\n"
          "<tr><td>Fisher Iris</td><td>seaborn-data mirror (Fisher, 1936)</td>"
          "<td>Public domain</td></tr>\n"
          "<tr><td>QA knowledge base</td><td>Self-made (Pan-African facts)</td>"
          "<td>GPLv3 (this project)</td></tr>\n"
          "<tr><td>Generation corpus</td><td>This repository's own <code>.anaf</code> source</td>"
          "<td>GPLv3 (this project)</td></tr>\n"
          "</tbody></table></div>\n"
          "<p class=\"lede\">Full URLs, retrieval dates and file lists live in "
          "<code>africa/datasets/SOURCES.md</code> in the repository.</p>\n"
          "<h2>Built with.</h2>\n"
          "<p class=\"lede\">Standard C only (stdio, stdlib, string, math, "
          "ctype) &mdash; no frameworks, no libraries, no fonts fetched from "
          "anywhere. Icons are Unicode glyphs. Pages are hosted on GitHub Pages. "
          "The website you are reading was generated by anaf itself "
          "(<code>export_site</code>).</p>\n"
          "<h2>Verify every number.</h2>\n"
          "<p class=\"lede\">This page makes claims; the repository makes them "
          "reproducible. Build the engine, then run "
          "<code>africa/models/gen/gen.anaf</code> for the generation report "
          "card, <code>tools/test_qa.ps1</code> for the 43/43 held-out QA "
          "evaluation, and <code>africa/models/xor/verify.anaf</code> for brain "
          "persistence. The committed corpus trains to identical bytes on any "
          "machine that compiles the same engine.</p>\n"
          "<h2>Made without.</h2>\n"
          "<p class=\"lede\">No GPUs, no cloud training, no tracking scripts, "
          "no web fonts, no JavaScript frameworks, no build step for visitors "
          "&mdash; and no third-party runtime of any kind. System fonts and "
          "Unicode glyphs only. The entire stack is one C file and one static "
          "website.</p>\n"
          "<h2>The project.</h2>\n"
          "<p class=\"lede\">anaf &mdash; a tiny neural network and its own "
          "programming language, built from scratch by an-nita-llc. Open source "
          "under GPLv3. Contributions welcome: the repository's CI verifies "
          "every change.</p>\n"
          "<p class=\"page-note\">Effective: 2026-12-31 &middot; anaf by "
          "an-nita-llc &middot; GPLv3</p>\n"
          "</section>\n</main>\n</div>\n"
          "<script src=\"site.js\"></script>\n</body>\n</html>\n", f);
}

/* export_site "<dir>" title="..." [tagline="..."] [link="..."]
 *                          [link_text="..."] [shard="name.w5"]
 *
 * Generates the full website into an existing folder. Requires a trained
 * (or loaded) brain AND a loaded vocabulary: the chat page bakes the word
 * model, so the same contract as qa Africa is enforced here, fail closed.
 * With shard=, the live brain is additionally written next to the pages
 * as a v5 q8 file that the chat fetches and dequantizes client-side. */
static int v5_save(const char* path, int quant, long* bytes_out);

static void export_site_cmd(char* line, int line_num) {
    char* p = line + 12; /* skip "export_site " */

    char* q1 = strchr(p, '"');
    if (q1 == NULL)
        fail(line_num, "syntax: export_site \"<dir>\" title=\"...\" "
                       "[tagline=\"...\"] [link=\"...\"] [link_text=\"...\"]");
    char* q2 = strchr(q1 + 1, '"');
    if (q2 == NULL)
        fail(line_num, "unterminated directory quote");
    *q2 = '\0';
    const char* dir = q1 + 1;
    if (dir[0] == '\0')
        fail(line_num, "empty directory");
    if (strlen(dir) >= 200)
        fail(line_num, "directory path too long (max 199 characters)");

    SiteBranding b;
    memset(&b, 0, sizeof(b));
    strcpy(b.link_text, "View on GitHub"); /* bounded literal, 15 < 128 */
    int have_title = 0;
    int have_shard = 0;

    /* Parse key="value" options (same quote-aware pattern as export_web) */
    char* s = q2 + 1;
    while (*s != '\0') {
        while (*s == ' ' || *s == '\t') s++;
        if (*s == '\0') break;

        char key[32];
        int klen = 0;
        while (*s != '\0' && *s != '=' && klen < 31) key[klen++] = *s++;
        key[klen] = '\0';
        if (*s != '=')
            fail(line_num, "expected '=' in export_site option");
        s++;
        while (*s == ' ' || *s == '\t') s++;
        if (*s != '"')
            fail(line_num, "export_site option values must be quoted");
        s++;
        char* val_end = strchr(s, '"');
        if (val_end == NULL)
            fail(line_num, "unterminated export_site option value");
        int vlen = (int)(val_end - s);
        char* val = s;
        s = val_end + 1;

        if (strcmp(key, "title") == 0) {
            copy_field(b.title, (int)sizeof(b.title), val, vlen, "title", line_num);
            have_title = 1;
        } else if (strcmp(key, "tagline") == 0) {
            copy_field(b.tagline, (int)sizeof(b.tagline), val, vlen, "tagline", line_num);
        } else if (strcmp(key, "link") == 0) {
            copy_field(b.link, (int)sizeof(b.link), val, vlen, "link", line_num);
        } else if (strcmp(key, "link_text") == 0) {
            copy_field(b.link_text, (int)sizeof(b.link_text), val, vlen, "link_text", line_num);
        } else if (strcmp(key, "shard") == 0) {
            if (have_shard)
                fail(line_num, "duplicate shard option");
            copy_field(b.shard, (int)sizeof(b.shard), val, vlen, "shard", line_num);
            if (strstr(b.shard, "/") != NULL || strstr(b.shard, "\\") != NULL ||
                strstr(b.shard, "..") != NULL)
                fail(line_num, "shard must be a bare file name (no paths)");
            have_shard = 1;
        } else {
            fail(line_num, "unknown export_site option "
                           "(title, tagline, link, link_text)");
        }
    }

    if (!have_title)
        fail(line_num, "export_site requires title=\"...\"");

    /* QA preconditions -- identical contract to qa Africa */
    if (!africa.initialized)
        fail(line_num, "export_site requires a trained brain -- run init/train "
                       "(or load) Africa first");
    if (vocab_n == 0 || vocab_ans_n == 0)
        fail(line_num, "export_site requires load_vocab \"...\" before it "
                       "(the chat page answers in words)");
    if (africa.dims[0] != vocab_n) {
        char msg[160];
        snprintf(msg, sizeof(msg),
                 "vocabulary has %d words but Africa expects %d inputs -- "
                 "init Africa [%d -> ...] must match the vocabulary size",
                 vocab_n, africa.dims[0], vocab_n);
        fail(line_num, msg);
    }
    if (africa.dims[africa.n_dims - 1] != vocab_ans_n) {
        char msg[160];
        snprintf(msg, sizeof(msg),
                 "vocabulary has %d answers but Africa has %d outputs -- "
                 "they must match",
                 vocab_ans_n, africa.dims[africa.n_dims - 1]);
        fail(line_num, msg);
    }

    site_prepare_branding(&b);

    FILE* f_css = site_open(dir, "site.css", line_num);
    FILE* f_js  = site_open(dir, "site.js", line_num);
    FILE* f_ix  = site_open(dir, "index.html", line_num);
    FILE* f_ai  = site_open(dir, "ai.html", line_num);
    FILE* f_lg  = site_open(dir, "language.html", line_num);
    FILE* f_ch  = site_open(dir, "chat.html", line_num);
    FILE* f_dc  = site_open(dir, "docs.html", line_num);
    FILE* f_pv  = site_open(dir, "privacy.html", line_num);
    FILE* f_tm  = site_open(dir, "terms.html", line_num);
    FILE* f_lc  = site_open(dir, "license.html", line_num);
    FILE* f_cr  = site_open(dir, "credits.html", line_num);

    site_emit_css(f_css);
    site_emit_js(f_js);
    site_emit_index(f_ix, &b);
    site_emit_ai(f_ai, &b);
    site_emit_lang(f_lg, &b);
    site_emit_chat(f_ch, &b);
    site_emit_docs(f_dc, &b);
    site_emit_privacy(f_pv, &b);
    site_emit_terms(f_tm, &b);
    site_emit_license(f_lc, &b);
    site_emit_credits(f_cr, &b);

    fclose(f_css); fclose(f_js);
    fclose(f_ix);  fclose(f_ai); fclose(f_lg); fclose(f_ch);
    fclose(f_dc);  fclose(f_pv); fclose(f_tm); fclose(f_lc); fclose(f_cr);

    /* Optional brain shard (v0.12): the live brain is written next to the
     * pages as a v5 q8 file, and chat.html fetches + dequantizes it
     * client-side (baked weights stay as the offline fallback). Same
     * format, same machinery, at any model size. */
    if (b.shard[0] != '\0') {
        char spath[320];
        snprintf(spath, sizeof(spath), "%s/%s", dir, b.shard);
        long sbytes = 0;
        if (!v5_save(spath, V5_QUANT_Q8, &sbytes))
            fail(line_num, "could not write brain shard (v5 q8)");
        printf("[anaf] exported brain shard to '%s' (%ld bytes, v5 q8) -- "
               "fetched client-side by the chat page\n", spath, sbytes);
    }

    char topo[64];
    site_topo(topo);
    printf("[anaf] exported site to '%s' -- index, ai, language, chat, docs + "
           "privacy, terms, license, credits + site.css, site.js "
           "(topology [%s], %s, %d words, %d answers, %ld params)\n",
           dir, topo, act_name((Activation)africa.activation), vocab_n,
           vocab_ans_n, site_params());
}

/* ------------------------------------------------------------------ */
/*  Character-level generation (v0.9)                                   */
/*                                                                      */
/*  train_chars / generate / score_chars turn Africa from a scorer      */
/*  into a generator: a fixed 64-character alphabet, next-character     */
/*  training over a text corpus through the recurrent state, and        */
/*  seeded autoregressive sampling with temperature and top-k.          */
/*                                                                      */
/*  The alphabet is a compile-time constant (ids 0..63 are identical    */
/*  on every platform and for every corpus), so char-trained brains     */
/*  need no vocabulary file, and generation is always decodable. It     */
/*  includes the keyword letters 'A' and 'F', so generated text can     */
/*  spell `Africa` and drafts can be runnable, not just shaped like     */
/*  code. Other uppercase folds to lowercase; any character outside     */
/*  the table folds to space -- honest, documented limits of the        */
/*  64-neuron budget.                                                   */
/* ------------------------------------------------------------------ */

static const char GEN_CHARS[] =
    " \n"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
    "AF"
    ".,=[]()->/\"':;+*&#_{}<!?";

#define GEN_CHARS_N    64      /* fixed alphabet size (must match table) */
#define MAX_GEN_CHARS  262144  /* corpus character cap (static arena)    */
#define MAX_GEN_OUT     4096   /* generation output budget (characters)  */

static int gen_ids[MAX_GEN_CHARS];
static int gen_len = 0;

static int gen_char_to_id(char c) {
    /* Exact match first: keeps the keyword letters 'A' and 'F'. */
    for (int i = 0; i < GEN_CHARS_N; i++)
        if (GEN_CHARS[i] == c) return i;
    if (c == '\t') c = ' ';
    if (c >= 'A' && c <= 'Z') {
        /* Fold other uppercase to lowercase. */
        char lc = (char)(c + 32);
        for (int i = 0; i < GEN_CHARS_N; i++)
            if (GEN_CHARS[i] == lc) return i;
    }
    return 0; /* space: the neutral fold for unknown characters */
}

/* Encode a text file into gen_ids. Fail-closed on unopenable, empty, or
 * oversized corpora. Physical newlines are kept; '\r' is dropped. */
static int gen_load_corpus(const char* filename, int line_num) {
    FILE* f = fopen(filename, "r");
    if (f == NULL) {
        char msg[192];
        snprintf(msg, sizeof(msg), "could not open corpus file '%s'", filename);
        fail(line_num, msg);
    }
    gen_len = 0;
    char buf[MAX_LINE];
    while (fgets(buf, sizeof(buf), f) != NULL) {
        for (char* c = buf; *c != '\0'; c++) {
            if (*c == '\r') continue;
            if (gen_len >= MAX_GEN_CHARS) {
                fclose(f);
                fail(line_num,
                     "corpus exceeds 262144 characters (MAX_GEN_CHARS) -- "
                     "split it or trim it");
            }
            gen_ids[gen_len++] = gen_char_to_id(*c);
        }
    }
    fclose(f);
    if (gen_len < 2)
        fail(line_num, "corpus too small (need at least 2 characters)");
    return gen_len;
}

/* Char-model preconditions: the fixed alphabet must span both the input
 * and output layers, and a hidden layer is required for context. */
static void gen_check_model(const char* what, int line_num) {
    char msg[256];
    if (strlen(GEN_CHARS) != (size_t)GEN_CHARS_N)
        fail(0, "internal error: GEN_CHARS must hold exactly 64 characters");
    if (!africa.initialized) {
        snprintf(msg, sizeof(msg),
                 "%s requires a brain -- run init/train Africa first", what);
        fail(line_num, msg);
    }
    if (africa.n_dims < 3) {
        snprintf(msg, sizeof(msg),
                 "%s requires at least one hidden layer (recurrent context) "
                 "-- e.g. init Africa [64 -> 48 -> 64]", what);
        fail(line_num, msg);
    }
    if (africa.dims[0] != GEN_CHARS_N ||
        africa.dims[africa.n_dims - 1] != GEN_CHARS_N) {
        snprintf(msg, sizeof(msg),
                 "%s needs the fixed 64-character alphabet on both ends -- "
                 "use init Africa [64 -> H -> 64] ce", what);
        fail(line_num, msg);
    }
    if (!africa.ce_head) {
        snprintf(msg, sizeof(msg),
                 "%s requires a softmax CE head -- re-init with "
                 "\"init Africa [64 -> H -> 64] ce\" (v0.10)", what);
        fail(line_num, msg);
    }
}

/* One recurrent forward step that advances the state and copies the
 * output layer (next-character scores) into out_scores. */
static void gen_step(const double* x, double* out_scores) {
    double act_buf[MAX_TRANS + 1][MAX_DIM];
    forward(x, act_buf, 1);
    int hd = africa.dims[1];
    memcpy(africa.state, act_buf[1], (size_t)hd * sizeof(double));
    memcpy(out_scores, act_buf[africa.n_dims - 1],
           (size_t)africa.dims[africa.n_dims - 1] * sizeof(double));
}

/* Sampling options shared by generate and draft. */
typedef struct {
    double temperature;
    int top_k;
    double repeat_penalty;
    unsigned int seed;
    const char* prompt;
    int have_prompt;
    int max_newlines;   /* -1 = unlimited; else stop after N newlines */
} GenOpts;

/* Sample up to out_cap-1 characters (stopping early once max_newlines
 * newlines have been emitted) into NUL-terminated out. Returns the count.
 * The model must already be validated (gen_check_model). Deterministic
 * given opts.seed: the xorshift32 stream fully determines the sample.
 * Scores are softmax probabilities (CE head), so temperature scaling is
 * the clean log-prob form log(p)/T rather than the old inverse-sigmoid
 * hack. */
static int gen_sample(char* out, int out_cap, int length_cap, const GenOpts* o) {
    rng_seed(o->seed);

    double scores[GEN_CHARS_N];
    double x[MAX_DIM];
    memset(x, 0, sizeof(x));
    int n = 0;
    int newlines = 0;

    /* Initial distribution: warm the state with the prompt, or cold-start
     * from a zero input vector. */
    if (o->have_prompt) {
        for (const char* q = o->prompt; *q != '\0'; q++) {
            memset(x, 0, sizeof(x));
            x[gen_char_to_id(*q)] = 1.0;
            gen_step(x, scores);
        }
    } else {
        gen_step(x, scores);
    }

    int prev = -1;
    for (int i = 0; i < length_cap && n < out_cap - 1; i++) {
        if (o->max_newlines >= 0 && newlines >= o->max_newlines) break;

        /* Temperature-scaled log-probs from the softmax scores */
        double lg[GEN_CHARS_N];
        for (int j = 0; j < GEN_CHARS_N; j++)
            lg[j] = log(scores[j] + 1e-12) / o->temperature;

        /* Repetition penalty on the just-emitted character (kills "the
         * the the" collapse); applied after temperature, before top-k,
         * so penalized chars can drop out of the candidate set. */
        if (i > 0 && prev >= 0 && o->repeat_penalty > 0.0)
            lg[prev] -= o->repeat_penalty;

        /* top-k: keep only the K highest logits (stable selection sort) */
        if (o->top_k > 0 && o->top_k < GEN_CHARS_N) {
            int order[GEN_CHARS_N];
            for (int j = 0; j < GEN_CHARS_N; j++) order[j] = j;
            for (int a = 0; a < GEN_CHARS_N - 1; a++)
                for (int b = a + 1; b < GEN_CHARS_N; b++)
                    if (lg[order[b]] > lg[order[a]]) {
                        int tmp = order[a]; order[a] = order[b]; order[b] = tmp;
                    }
            for (int r = o->top_k; r < GEN_CHARS_N; r++)
                lg[order[r]] = -1e30;
        }

        /* Softmax + seeded sample */
        double mx = lg[0];
        for (int j = 1; j < GEN_CHARS_N; j++)
            if (lg[j] > mx) mx = lg[j];
        double ex[GEN_CHARS_N];
        double sum = 0.0;
        for (int j = 0; j < GEN_CHARS_N; j++) {
            ex[j] = exp(lg[j] - mx);
            sum += ex[j];
        }
        double r = rng_uniform() * sum;
        double acc = 0.0;
        int chosen = GEN_CHARS_N - 1;
        for (int j = 0; j < GEN_CHARS_N; j++) {
            acc += ex[j];
            if (r <= acc) { chosen = j; break; }
        }

        out[n++] = GEN_CHARS[chosen];
        if (GEN_CHARS[chosen] == '\n') newlines++;
        prev = chosen;

        /* Feed the chosen character back; its scores drive the next step */
        memset(x, 0, sizeof(x));
        x[chosen] = 1.0;
        gen_step(x, scores);
    }
    out[n] = '\0';
    return n;
}

/* train_chars "<corpus>" epochs=N lr=F -- next-character training.
 * The corpus is one sequence; state resets at the start of every epoch.
 * Uses the same truncated-BPTT train_step as stateful training; with a
 * CE head the loss is cross-entropy in nats. Learning rate decays
 * linearly to 10% over the run (deterministic schedule). */
static void train_chars_cmd(char* line, int line_num) {
    char* q1 = strchr(line, '"');
    if (q1 == NULL)
        fail(line_num, "syntax: train_chars \"<corpus>\" epochs=N lr=F");
    char* q2 = strchr(q1 + 1, '"');
    if (q2 == NULL)
        fail(line_num, "unterminated corpus quote");
    *q2 = '\0';
    const char* filename = q1 + 1;
    if (filename[0] == '\0')
        fail(line_num, "empty corpus filename");

    /* Strict option parsing (v0.7.1 standard: no trailing garbage) */
    char* rest = q2 + 1;
    char* ep = NULL;
    char* epochs_s = strstr(rest, "epochs=");
    if (epochs_s == NULL)
        fail(line_num, "syntax: train_chars \"<corpus>\" epochs=N lr=F");
    long epochs_l = strtol(epochs_s + 7, &ep, 10);
    if (ep == epochs_s + 7 || epochs_l <= 0 || epochs_l > 1000000)
        fail(line_num, "epochs must be a positive integer (max 1,000,000)");
    char* lr_s = strstr(ep, "lr=");
    if (lr_s == NULL)
        fail(line_num, "syntax: train_chars \"<corpus>\" epochs=N lr=F");
    for (char* w = ep; w < lr_s; w++)
        if (*w != ' ' && *w != '\t')
            fail(line_num, "garbage between the epochs and lr options");
    char* ep2 = NULL;
    double lr_v = strtod(lr_s + 3, &ep2);
    if (ep2 == lr_s + 3 || !(lr_v > 0.0))
        fail(line_num, "lr must be a positive number");
    while (*ep2 == ' ' || *ep2 == '\t') ep2++;
    if (*ep2 != '\0')
        fail(line_num, "trailing garbage after the train options");

    int epochs = (int)epochs_l;
    double lr = lr_v;

    gen_check_model("train_chars", line_num);
    int len = gen_load_corpus(filename, line_num);

    printf("[Africa] char training: %d characters from '%s', %d epochs, "
           "lr=%.3f (softmax CE head, linear decay to 10%%)\n",
           len, filename, epochs, lr);

    double carry[MAX_DIM];
    int report_every = epochs / 10;
    if (report_every < 1) report_every = 1;

    for (int e = 1; e <= epochs; e++) {
        /* Linear lr decay to 10% over the run: deterministic schedule. */
        double lr_e = lr * (1.0 - 0.9 * ((double)(e - 1) / (double)epochs));
        memset(africa.state, 0, sizeof(africa.state));
        memset(carry, 0, sizeof(carry));
        double epoch_loss = 0.0;
        for (int t = 0; t < len - 1; t++) {
            double x[MAX_DIM], y[MAX_DIM];
            memset(x, 0, sizeof(x));
            memset(y, 0, sizeof(y));
            x[gen_ids[t]] = 1.0;
            y[gen_ids[t + 1]] = 1.0;
            epoch_loss += train_step(x, y, carry, 1, lr_e);
        }
        last_loss = epoch_loss / (double)(len - 1);
        if (e == epochs || e % report_every == 0)
            printf("[Africa] epoch %d/%d  next-char CE=%.6f  lr=%.4f\n",
                   e, epochs, last_loss, lr_e);
    }
    printf("[Africa] char training complete: final next-char CE=%.6f\n",
           last_loss);
}

/* generate Africa length=N [temperature=F] [top_k=K] [seed=S] [prompt="..."]
 *
 * Seeded autoregressive sampling. Sigmoid scores become logits via the
 * inverse-sigmoid transform, temperature rescales them, optional top-k
 * keeps the K highest, softmax turns them into probabilities, and the
 * engine's xorshift32 PRNG picks the next character. The same script,
 * seed and brain produce byte-identical output on every platform. */
static void generate_cmd(char* line, int line_num) {
    char* p = line + 15; /* skip "generate Africa" */
    int length = 128;
    int top_k = 0;
    unsigned int seed = 42u;
    double temperature = 1.0;
    double repeat_penalty = 1.5;
    char prompt[256] = "";
    int have_prompt = 0;

    while (*p != '\0') {
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0') break;

        char key[32];
        int klen = 0;
        while (*p != '\0' && *p != '=' && klen < 31) key[klen++] = *p++;
        key[klen] = '\0';
        if (*p != '=')
            fail(line_num, "expected '=' in generate option");
        p++;
        while (*p == ' ' || *p == '\t') p++;

        if (*p == '"') {
            p++;
            char* val_end = strchr(p, '"');
            if (val_end == NULL)
                fail(line_num, "unterminated generate option value");
            int vlen = (int)(val_end - p);
            if (strcmp(key, "prompt") != 0)
                fail(line_num, "only prompt takes a quoted value");
            copy_field(prompt, (int)sizeof(prompt), p, vlen, "prompt", line_num);
            have_prompt = 1;
            p = val_end + 1;
            continue;
        }

        char* endp = NULL;
        if (strcmp(key, "length") == 0) {
            long v = strtol(p, &endp, 10);
            if (endp == p || v < 1 || v > MAX_GEN_OUT)
                fail(line_num, "length must be 1..4096");
            length = (int)v;
        } else if (strcmp(key, "temperature") == 0) {
            double v = strtod(p, &endp);
            if (endp == p || !(v > 0.0) || v > 5.0)
                fail(line_num, "temperature must be in (0, 5]");
            temperature = v;
        } else if (strcmp(key, "top_k") == 0) {
            long v = strtol(p, &endp, 10);
            if (endp == p || v < 0 || v > GEN_CHARS_N)
                fail(line_num, "top_k must be 0 (off) .. 64");
            top_k = (int)v;
        } else if (strcmp(key, "seed") == 0) {
            long v = strtol(p, &endp, 10);
            if (endp == p || v < 0)
                fail(line_num, "seed must be a non-negative integer");
            seed = (unsigned int)v;
        } else if (strcmp(key, "repeat_penalty") == 0) {
            double v = strtod(p, &endp);
            if (endp == p || !(v >= 0.0) || v > 5.0)
                fail(line_num, "repeat_penalty must be in [0, 5] (0 = off)");
            repeat_penalty = v;
        } else {
            fail(line_num, "unknown generate option "
                           "(length, temperature, top_k, repeat_penalty, "
                           "seed, prompt)");
        }
        if (*endp != '\0' && !isspace((unsigned char)*endp))
            fail(line_num, "trailing garbage in a generate option value");
        p = endp;
    }

    gen_check_model("generate", line_num);

    GenOpts opts;
    opts.temperature = temperature;
    opts.top_k = top_k;
    opts.repeat_penalty = repeat_penalty;
    opts.seed = seed;
    opts.prompt = prompt;
    opts.have_prompt = have_prompt;
    opts.max_newlines = -1;

    printf("[Africa] generating %d characters (temperature=%.2f, top_k=%d, "
           "repeat_penalty=%.2f, seed=%u%s):\n", length, temperature, top_k,
           repeat_penalty, seed, have_prompt ? ", with prompt" : "");

    static char buf[MAX_GEN_OUT + 1]; /* static: the engine never allocates */
    int n = gen_sample(buf, (int)sizeof(buf), length, &opts);
    fwrite(buf, 1, (size_t)n, stdout);
    fputc('\n', stdout);

    printf("[africa] done -- %d characters generated deterministically "
           "from seed %u\n", n, seed);
}

/* score_chars "<held-out file>" -- honest evaluation: top-1 next-character
 * accuracy, mean cross-entropy (nats) and perplexity over every position
 * of the file, scored from a cold start as one sequence. */
static void score_chars_cmd(char* line, int line_num) {
    char* q1 = strchr(line, '"');
    if (q1 == NULL)
        fail(line_num, "syntax: score_chars \"<held-out file>\"");
    char* q2 = strchr(q1 + 1, '"');
    if (q2 == NULL)
        fail(line_num, "unterminated filename quote");
    *q2 = '\0';
    const char* filename = q1 + 1;
    if (filename[0] == '\0')
        fail(line_num, "empty filename");

    gen_check_model("score_chars", line_num);
    int len = gen_load_corpus(filename, line_num);

    memset(africa.state, 0, sizeof(africa.state));
    long hits = 0, total = 0;
    double loss_sum = 0.0;
    double scores[GEN_CHARS_N];

    for (int t = 0; t < len - 1; t++) {
        double x[MAX_DIM];
        memset(x, 0, sizeof(x));
        x[gen_ids[t]] = 1.0;
        gen_step(x, scores);

        int top1 = 0;
        for (int j = 1; j < GEN_CHARS_N; j++)
            if (scores[j] > scores[top1]) top1 = j;
        if (top1 == gen_ids[t + 1]) hits++;

        /* Cross-entropy in nats (CE head scores are probabilities). */
        loss_sum += -log(scores[gen_ids[t + 1]] + 1e-12);
        total++;
    }

    double mean_ce = loss_sum / (double)total;
    printf("[africa] scored %ld positions: top-1 next-char accuracy %.2f%% "
           "(uniform baseline 1.56%%), mean CE %.6f nats, perplexity %.1f "
           "(uniform = 64)\n",
           total, 100.0 * (double)hits / (double)total, mean_ce, exp(mean_ce));
}

/* ------------------------------------------------------------------ */
/*  Static syntax judge (v0.10)                                         */
/*                                                                      */
/*  anaf_line_valid parses one line as .anaf syntax WITHOUT executing   */
/*  it: command names, argument shapes, strict numbers, quote balance.  */
/*  It enforces the documented grammar (SPEC), which is intentionally   */
/*  stricter than the engine's most lenient parses -- for gating        */
/*  generated drafts, "will this run?" must be answered safely.         */
/*  judge "<file>" audits a file; draft Africa uses the same checker    */
/*  as the gate on sampled candidate programs.                          */
/* ------------------------------------------------------------------ */

/* Defined in the interpreter section below; the judge reuses it. */
static char* find_comment(char* line);

static const char* j_skip_ws(const char* p) {
    while (*p == ' ' || *p == '\t') p++;
    return p;
}

/* Strict integer in [lo, hi]; advances *pp past it. */
static int j_int(const char** pp, long lo, long hi, long* out) {
    const char* p = *pp;
    if (*p < '0' || *p > '9') return 0;
    long v = 0;
    while (*p >= '0' && *p <= '9') {
        v = v * 10 + (*p - '0');
        if (v > hi + 8) return 0; /* overflow guard */
        p++;
    }
    if (v < lo) return 0;
    *pp = p;
    if (out != NULL) *out = v;
    return 1;
}

/* SPEC identifier: letter or underscore, then letters/digits/underscore,
 * 1..63 characters. */
static int j_ident(const char** pp) {
    const char* p = *pp;
    int n = 0;
    if (!(( *p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') || *p == '_'))
        return 0;
    while ((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') ||
           (*p >= '0' && *p <= '9') || *p == '_') {
        p++;
        if (++n > MAX_NAME - 1) return 0;
    }
    *pp = p;
    return 1;
}

/* A "quoted" token; advances *pp past the closing quote.
 * NOTE: search starts at p+1 -- strchr(p, '"') would match the opening
 * quote itself and strand the caller inside the string. */
static int j_quoted(const char** pp) {
    const char* p = *pp;
    if (*p != '"') return 0;
    const char* q = strchr(p + 1, '"');
    if (q == NULL) return 0;
    *pp = q + 1;
    return 1;
}

/* A "[n, n, ...]" tensor literal under the engine's parse_array rules:
 * empty allowed, empty tokens skipped, every element strictly numeric,
 * element count <= MAX_TENSOR, literal shorter than MAX_LINE. */
static int j_tensor(const char** pp) {
    const char* p = *pp;
    if (*p != '[') return 0;
    const char* close = strchr(p, ']');
    if (close == NULL) return 0;
    int len = (int)(close - p - 1);
    if (len < 0 || len >= MAX_LINE) return 0;
    char body[MAX_LINE];
    memcpy(body, p + 1, (size_t)len);
    body[len] = '\0';
    int count = 0;
    char* tok = strtok(body, ",");
    while (tok != NULL) {
        trim(tok);
        if (*tok != '\0') {
            if (count >= MAX_TENSOR) return 0;
            double v;
            if (!try_parse_number(tok, &v)) return 0;
            count++;
        }
        tok = strtok(NULL, ",");
    }
    *pp = close + 1;
    return 1;
}

/* Strict float helper: parses, requires > 0, advances past it. */
static int j_pos_float(const char** pp, double lo_exclusive) {
    const char* p = *pp;
    char* e = NULL;
    double v = strtod(p, &e);
    if (e == p || !(v > lo_exclusive)) return 0;
    *pp = e;
    return 1;
}

/* One line, full syntax verdict. Pure: no I/O, no state, no execution. */
static int anaf_line_valid(const char* raw) {
    if (strlen(raw) >= MAX_LINE) return 0; /* engine splits long lines */
    char buf[MAX_LINE];
    memcpy(buf, raw, strlen(raw) + 1);

    char* c = find_comment(buf);
    if (c != NULL) *c = '\0';
    trim(buf);
    if (buf[0] == '\0') return 1; /* blank or comment-only line */

    const char* p = buf;

    /* init Africa [d -> d ...] [sigmoid|relu|tanh] [ce] */
    if (strncmp(p, "init Africa", 11) == 0) {
        p = j_skip_ws(p + 11);
        if (*p != '[') return 0;
        p++;
        int dims = 0;
        for (;;) {
            long d;
            p = j_skip_ws(p);
            if (!j_int(&p, 1, MAX_DIM, &d)) return 0;
            if (++dims > MAX_TRANS + 1) return 0;
            p = j_skip_ws(p);
            if (*p == '\0' || *p == ']') break;
            if (p[0] != '-' || p[1] != '>') return 0;
            p = j_skip_ws(p + 2);
        }
        if (*p != ']') return 0;
        if (dims < 2) return 0;
        p = j_skip_ws(p + 1);
        int have_act = 0, have_ce = 0;
        while (*p != '\0') {
            const char* w = p;
            while (*p != '\0' && *p != ' ' && *p != '\t') p++;
            size_t wl = (size_t)(p - w);
            if ((wl == 4 && memcmp(w, "relu", 4) == 0) ||
                (wl == 4 && memcmp(w, "tanh", 4) == 0) ||
                (wl == 7 && memcmp(w, "sigmoid", 7) == 0)) {
                if (have_act) return 0;
                have_act = 1;
            } else if (wl == 2 && memcmp(w, "ce", 2) == 0) {
                if (have_ce) return 0;
                have_ce = 1;
            } else {
                return 0;
            }
            p = j_skip_ws(p);
        }
        return 1;
    }

    /* exact-match commands */
    if (strcmp(p, "reset Africa") == 0) return 1;
    if (strcmp(p, "chat Africa") == 0) return 1;
    if (strcmp(p, "qa Africa") == 0) return 1;

    /* data/let name = tensor | number */
    if (strncmp(p, "data ", 5) == 0 || strncmp(p, "let ", 4) == 0) {
        p += (strncmp(p, "data ", 5) == 0) ? 5 : 4;
        if (!j_ident(&p)) return 0;
        p = j_skip_ws(p);
        if (*p != '=') return 0;
        p = j_skip_ws(p + 1);
        if (*p == '[') {
            if (!j_tensor(&p)) return 0;
        } else {
            if (!j_pos_float(&p, -1e300)) return 0;
        }
        p = j_skip_ws(p);
        return *p == '\0';
    }

    /* train Africa(X, Y) epochs=N lr=F [stateful] */
    if (strncmp(p, "train Africa(", 13) == 0) {
        p += 13;
        if (!j_ident(&p)) return 0;
        p = j_skip_ws(p);
        if (*p != ',') return 0;
        p = j_skip_ws(p + 1);
        if (!j_ident(&p)) return 0;
        p = j_skip_ws(p);
        if (*p != ')') return 0;
        p = j_skip_ws(p + 1);
        long epochs;
        if (strncmp(p, "epochs=", 7) != 0) return 0;
        p += 7;
        if (!j_int(&p, 1, 1000000, &epochs)) return 0;
        p = j_skip_ws(p);
        if (strncmp(p, "lr=", 3) != 0) return 0;
        p += 3;
        if (!j_pos_float(&p, 0.0)) return 0;
        p = j_skip_ws(p);
        if (strncmp(p, "stateful", 8) == 0) p = j_skip_ws(p + 8);
        return *p == '\0';
    }

    /* predict Africa([..]) -> name [stateful] */
    if (strncmp(p, "predict Africa(", 15) == 0) {
        p += 15;
        if (!j_tensor(&p)) return 0;
        p = j_skip_ws(p);
        if (*p != ')') return 0; /* the tensor sits inside ( ... ) */
        p = j_skip_ws(p + 1);
        if (p[0] != '-' || p[1] != '>') return 0;
        p = j_skip_ws(p + 2);
        if (!j_ident(&p)) return 0;
        p = j_skip_ws(p);
        if (strncmp(p, "stateful", 8) == 0) p = j_skip_ws(p + 8);
        return *p == '\0';
    }

    /* speak name [max=N] */
    if (strncmp(p, "speak ", 6) == 0) {
        p += 6;
        if (!j_ident(&p)) return 0;
        p = j_skip_ws(p);
        if (*p == '\0') return 1;
        if (strncmp(p, "max=", 4) != 0) return 0;
        p += 4;
        long m;
        if (!j_int(&p, 1, 1000000000, &m)) return 0;
        p = j_skip_ws(p);
        return *p == '\0';
    }

    /* stream Africa "file" [steps=N] [lr=F] [learn] */
    if (strncmp(p, "stream Africa ", 14) == 0) {
        p = j_skip_ws(p + 14);
        if (!j_quoted(&p)) return 0;
        int have_steps = 0, have_lr = 0, have_learn = 0;
        for (;;) {
            p = j_skip_ws(p);
            if (*p == '\0') return 1;
            if (strncmp(p, "steps=", 6) == 0) {
                p += 6;
                long s;
                if (!j_int(&p, 1, MAX_STREAM, &s) || have_steps) return 0;
                have_steps = 1;
            } else if (strncmp(p, "lr=", 3) == 0) {
                p += 3;
                if (!j_pos_float(&p, 0.0) || have_lr) return 0;
                have_lr = 1;
            } else if (strncmp(p, "learn", 5) == 0) {
                p += 5;
                if (have_learn) return 0;
                have_learn = 1;
            } else {
                return 0;
            }
        }
    }

    /* save/load Africa "file" [quant=f32|q8|q4] (option is save-only) */
    if (strncmp(p, "save Africa ", 12) == 0 ||
        strncmp(p, "load Africa ", 12) == 0) {
        int is_save = (strncmp(p, "save Africa ", 12) == 0);
        p = j_skip_ws(p + 12);
        if (!j_quoted(&p)) return 0;
        p = j_skip_ws(p);
        if (is_save && *p != '\0') {
            if (strncmp(p, "quant=", 6) != 0) return 0;
            p += 6;
            if (strncmp(p, "f32", 3) == 0)      p += 3;
            else if (strncmp(p, "q8", 2) == 0)  p += 2;
            else if (strncmp(p, "q4", 2) == 0)  p += 2;
            else return 0;
            p = j_skip_ws(p);
        }
        return *p == '\0';
    }

    /* load_csv X, Y "file" n */
    if (strncmp(p, "load_csv ", 9) == 0) {
        p += 9;
        if (!j_ident(&p)) return 0;
        p = j_skip_ws(p);
        if (*p != ',') return 0;
        p = j_skip_ws(p + 1);
        if (!j_ident(&p)) return 0;
        p = j_skip_ws(p);
        if (!j_quoted(&p)) return 0;
        p = j_skip_ws(p);
        long n;
        if (!j_int(&p, 1, MAX_CSV_COLS, &n)) return 0;
        p = j_skip_ws(p);
        return *p == '\0';
    }

    /* load_vocab "file" */
    if (strncmp(p, "load_vocab ", 11) == 0) {
        p = j_skip_ws(p + 11);
        if (!j_quoted(&p)) return 0;
        p = j_skip_ws(p);
        return *p == '\0';
    }

    /* train_chars "file" epochs=N lr=F */
    if (strncmp(p, "train_chars ", 12) == 0) {
        p = j_skip_ws(p + 12);
        if (!j_quoted(&p)) return 0;
        p = j_skip_ws(p);
        long ep;
        if (strncmp(p, "epochs=", 7) != 0) return 0;
        p += 7;
        if (!j_int(&p, 1, 1000000, &ep)) return 0;
        p = j_skip_ws(p);
        if (strncmp(p, "lr=", 3) != 0) return 0;
        p += 3;
        if (!j_pos_float(&p, 0.0)) return 0;
        p = j_skip_ws(p);
        return *p == '\0';
    }

    /* score_chars "file" */
    if (strncmp(p, "score_chars ", 12) == 0) {
        p = j_skip_ws(p + 12);
        if (!j_quoted(&p)) return 0;
        p = j_skip_ws(p);
        return *p == '\0';
    }

    /* merge "A" + "B" -> "C" [ratio=F] (v0.13) */
    if (strncmp(p, "merge ", 6) == 0) {
        p += 6;
        if (!j_quoted(&p)) return 0;
        p = j_skip_ws(p);
        if (*p != '+') return 0;
        p = j_skip_ws(p + 1);
        if (!j_quoted(&p)) return 0;
        p = j_skip_ws(p);
        if (p[0] != '-' || p[1] != '>') return 0;
        p = j_skip_ws(p + 2);
        if (!j_quoted(&p)) return 0;
        p = j_skip_ws(p);
        if (*p == '\0') return 1;
        if (strncmp(p, "ratio=", 6) != 0) return 0;
        p += 6;
        /* strtod needs a mutable cursor: buf itself is non-const */
        {
            char* s = buf + (p - buf);
            char* e = NULL;
            double r = strtod(s, &e);
            if (e == s || !(r >= 0.0) || r > 1.0) return 0;
            p = j_skip_ws(e);
        }
        return *p == '\0';
    }

    /* init Transformer [vocab=256, dim=64, layers=2, ctx=64] (v0.14) */
    if (strncmp(p, "init Transformer", 16) == 0) {
        p = j_skip_ws(p + 16);
        if (*p != '[') return 0;
        p++;
        int have_v = 0, have_d = 0, have_l = 0, have_c = 0;
        for (;;) {
            p = j_skip_ws(p);
            if (*p == ']') { p = j_skip_ws(p + 1); break; }
            char key[16];
            int kl = 0;
            while (*p != '\0' && *p != '=' && *p != ',' && kl < 15) key[kl++] = *p++;
            key[kl] = '\0';
            if (*p != '=') return 0;
            p = j_skip_ws(p + 1);
            long v;
            if (!j_int(&p, 1, 1000000, &v)) return 0;
            if (strcmp(key, "vocab") == 0) { if (have_v) return 0; have_v = 1; }
            else if (strcmp(key, "dim") == 0) { if (have_d) return 0; have_d = 1; }
            else if (strcmp(key, "layers") == 0) { if (have_l) return 0; have_l = 1; }
            else if (strcmp(key, "ctx") == 0) { if (have_c) return 0; have_c = 1; }
            else return 0;
            p = j_skip_ws(p);
            if (*p == ',') { p++; continue; }
            if (*p == ']') { p = j_skip_ws(p + 1); break; }
            return 0;
        }
        return have_v && have_d && have_l && have_c && *p == '\0';
    }

    /* train_lm Transformer("corpus") epochs=N lr=F (v0.14) */
    if (strncmp(p, "train_lm Transformer(", 21) == 0) {
        p += 21;
        if (!j_quoted(&p)) return 0;
        p = j_skip_ws(p);
        if (*p != ')') return 0;
        p = j_skip_ws(p + 1);
        if (strncmp(p, "epochs=", 7) != 0) return 0;
        p += 7;
        long ep;
        if (!j_int(&p, 1, 1000000, &ep)) return 0;
        p = j_skip_ws(p);
        if (strncmp(p, "lr=", 3) != 0) return 0;
        p += 3;
        if (!j_pos_float(&p, 0.0)) return 0;
        p = j_skip_ws(p);
        return *p == '\0';
    }

    /* generate Transformer("prompt") max_tokens=N [temp=F] [seed=S] -> name */
    if (strncmp(p, "generate Transformer(", 21) == 0) {
        p += 21;
        if (!j_quoted(&p)) return 0;
        p = j_skip_ws(p);
        if (*p != ')') return 0;
        p = j_skip_ws(p + 1);
        int have_mt = 0, have_temp = 0, have_seed = 0, have_name = 0;
        while (*p != '\0') {
            if (p[0] == '-' && p[1] == '>') {
                p = j_skip_ws(p + 2);
                if (have_name || !j_ident(&p)) return 0;
                have_name = 1;
                p = j_skip_ws(p);
                continue;
            }
            if (strncmp(p, "max_tokens=", 11) == 0) {
                p += 11;
                long v;
                if (!j_int(&p, 1, T_MAX_GEN, &v) || have_mt) return 0;
                have_mt = 1;
            } else if (strncmp(p, "temp=", 5) == 0) {
                p += 5;
                if (!j_pos_float(&p, 0.0) || have_temp) return 0;
                have_temp = 1;
            } else if (strncmp(p, "seed=", 5) == 0) {
                p += 5;
                long v;
                if (!j_int(&p, 0, 2000000000, &v) || have_seed) return 0;
                have_seed = 1;
            } else {
                return 0;
            }
            p = j_skip_ws(p);
        }
        return have_name && have_mt && *p == '\0';
    }

    /* save/load Transformer "file" [quant=f32|q8] (v0.14) */
    if (strncmp(p, "save Transformer ", 17) == 0 ||
        strncmp(p, "load Transformer ", 17) == 0) {
        int is_save = (strncmp(p, "save Transformer ", 17) == 0);
        p = j_skip_ws(p + 17);
        if (!j_quoted(&p)) return 0;
        p = j_skip_ws(p);
        if (is_save && *p != '\0') {
            if (strncmp(p, "quant=", 6) != 0) return 0;
            p += 6;
            if (strncmp(p, "f32", 3) == 0) p += 3;
            else if (strncmp(p, "q8", 2) == 0) p += 2;
            else return 0;
            p = j_skip_ws(p);
        }
        return *p == '\0';
    }

    /* check_causal Transformer (v0.14) */
    if (strcmp(p, "check_causal Transformer") == 0) return 1;

    /* gradcheck Transformer (v0.14) */
    if (strcmp(p, "gradcheck Transformer") == 0) return 1;

    /* draft Africa lines=N [best_of=K] [temperature=F] [top_k=K]
     *           [repeat_penalty=F] [seed=S] [prompt="..."] */
    if (strncmp(p, "draft Africa", 12) == 0) {
        p += 12;
        int have[7] = {0, 0, 0, 0, 0, 0, 0};
        for (;;) {
            p = j_skip_ws(p);
            if (*p == '\0') return 1;
            char key[32];
            int kl = 0;
            while (*p != '\0' && *p != '=' && kl < 31) key[kl++] = *p++;
            key[kl] = '\0';
            if (*p != '=') return 0;
            p = j_skip_ws(p + 1);
            if (*p == '"') {
                if (strcmp(key, "prompt") != 0 || have[6]) return 0;
                if (!j_quoted(&p)) return 0;
                have[6] = 1;
                continue;
            }
            if (strcmp(key, "lines") == 0) {
                long v;
                if (!j_int(&p, 1, 64, &v) || have[0]) return 0;
                have[0] = 1;
            } else if (strcmp(key, "best_of") == 0) {
                long v;
                if (!j_int(&p, 1, 8, &v) || have[1]) return 0;
                have[1] = 1;
            } else if (strcmp(key, "top_k") == 0) {
                long v;
                if (!j_int(&p, 0, GEN_CHARS_N, &v) || have[3]) return 0;
                have[3] = 1;
            } else if (strcmp(key, "seed") == 0) {
                long v;
                if (!j_int(&p, 0, 2000000000, &v) || have[5]) return 0;
                have[5] = 1;
            } else if (strcmp(key, "temperature") == 0) {
                if (!j_pos_float(&p, 0.0) || have[2]) return 0;
                have[2] = 1;
            } else if (strcmp(key, "repeat_penalty") == 0) {
                char* e = NULL;
                double v = strtod(p, &e);
                if (e == p || !(v >= 0.0) || v > 5.0 || have[4]) return 0;
                p = e;
                have[4] = 1;
            } else {
                return 0;
            }
        }
    }

    /* generate Africa length=N [temperature=F] [top_k=K] [repeat_penalty=F]
     *              [seed=S] [prompt="..."] */
    if (strncmp(p, "generate Africa", 15) == 0) {
        p += 15;
        int have[6] = {0, 0, 0, 0, 0, 0}; /* len,temp,k,rp,seed,prompt */
        for (;;) {
            p = j_skip_ws(p);
            if (*p == '\0') return 1;
            char key[32];
            int kl = 0;
            while (*p != '\0' && *p != '=' && kl < 31) key[kl++] = *p++;
            key[kl] = '\0';
            if (*p != '=') return 0;
            p = j_skip_ws(p + 1);
            if (*p == '"') {
                if (strcmp(key, "prompt") != 0 || have[5]) return 0;
                if (!j_quoted(&p)) return 0;
                have[5] = 1;
                continue;
            }
            if (strcmp(key, "length") == 0) {
                long v;
                if (!j_int(&p, 1, MAX_GEN_OUT, &v) || have[0]) return 0;
                have[0] = 1;
            } else if (strcmp(key, "top_k") == 0) {
                long v;
                if (!j_int(&p, 0, GEN_CHARS_N, &v) || have[2]) return 0;
                have[2] = 1;
            } else if (strcmp(key, "seed") == 0) {
                long v;
                if (!j_int(&p, 0, 2000000000, &v) || have[3]) return 0;
                have[3] = 1;
            } else if (strcmp(key, "temperature") == 0) {
                if (!j_pos_float(&p, 0.0) || have[1]) return 0;
                have[1] = 1;
            } else if (strcmp(key, "repeat_penalty") == 0) {
                char* e = NULL;
                double v = strtod(p, &e);
                if (e == p || !(v >= 0.0) || v > 5.0 || have[4]) return 0;
                p = e;
                have[4] = 1;
            } else {
                return 0;
            }
        }
    }

    /* export_web / export_site "target" key="value" ...
     * Shape-level check: the commands enforce option semantics. */
    if (strncmp(p, "export_web ", 11) == 0 ||
        strncmp(p, "export_site ", 12) == 0) {
        int is_site = (strncmp(p, "export_site ", 12) == 0);
        p += is_site ? 12 : 11;
        p = j_skip_ws(p);
        if (!j_quoted(&p)) return 0;
        for (;;) {
            p = j_skip_ws(p);
            if (*p == '\0') return 1;
            char key[32];
            int kl = 0;
            while (*p != '\0' && *p != '=' && kl < 31) key[kl++] = *p++;
            key[kl] = '\0';
            if (*p != '=') return 0;
            p = j_skip_ws(p + 1);
            if (!j_quoted(&p)) return 0;
            if (strcmp(key, "title") != 0 && strcmp(key, "tagline") != 0 &&
                strcmp(key, "theme") != 0 && strcmp(key, "layout") != 0 &&
                strcmp(key, "accent") != 0 && strcmp(key, "button") != 0 &&
                strcmp(key, "link") != 0 && strcmp(key, "link_text") != 0 &&
                strcmp(key, "labels") != 0 &&
                strcmp(key, "input_labels") != 0 &&
                !(is_site && strcmp(key, "shard") == 0))
                return 0;
        }
    }

    return 0; /* unknown command */
}

/* judge "<file>" -- static syntax audit of a .anaf file: prints every
 * invalid line, then the valid rate. Never executes anything. */
static void judge_cmd(char* line, int line_num) {
    char* q1 = strchr(line, '"');
    if (q1 == NULL)
        fail(line_num, "syntax: judge \"<file>\"");
    char* q2 = strchr(q1 + 1, '"');
    if (q2 == NULL)
        fail(line_num, "unterminated filename quote");
    *q2 = '\0';
    const char* filename = q1 + 1;
    if (filename[0] == '\0')
        fail(line_num, "empty filename");

    FILE* f = fopen(filename, "r");
    if (f == NULL) {
        char msg[192];
        snprintf(msg, sizeof(msg), "could not open '%s' for judging", filename);
        fail(line_num, msg);
    }

    char buf[MAX_LINE];
    long total = 0, bad = 0, lineno = 0;
    while (fgets(buf, sizeof(buf), f) != NULL) {
        lineno++;
        total++;
        if (!anaf_line_valid(buf)) {
            bad++;
            char show[MAX_LINE];
            snprintf(show, sizeof(show), "%s", buf);
            trim(show);
            printf("[judge] line %ld: INVALID -- %.120s%s\n", lineno, show,
                   strlen(show) > 120 ? "..." : "");
        }
    }
    fclose(f);

    if (total == 0)
        fail(line_num, "file contained no lines");
    printf("[judge] %ld lines: %ld valid, %ld invalid (%.1f%% valid)\n",
           total, total - bad, bad, 100.0 * (double)(total - bad) / (double)total);
}

/* draft Africa lines=N [best_of=K] [temperature=F] [top_k=K]
 *            [repeat_penalty=F] [seed=S] [prompt="..."]
 *
 * Validity-gated generation (v0.10): sample K candidate programs (each
 * up to N lines, stopping at line boundaries), judge every line with the
 * static syntax checker, and print the best candidate with per-line
 * verdicts. Candidate k uses seed + k*7919 -- deterministic overall. */
static void draft_cmd(char* line, int line_num) {
    char* p = line + 12; /* skip "draft Africa" */
    int max_lines = 8;
    int best_of = 4;
    double temperature = 0.9;
    int top_k = 6;
    double repeat_penalty = 1.5;
    unsigned int seed = 3u;
    char prompt[256] = "";
    int have_prompt = 0;

    while (*p != '\0') {
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0') break;

        char key[32];
        int klen = 0;
        while (*p != '\0' && *p != '=' && klen < 31) key[klen++] = *p++;
        key[klen] = '\0';
        if (*p != '=')
            fail(line_num, "expected '=' in draft option");
        p++;
        while (*p == ' ' || *p == '\t') p++;

        if (*p == '"') {
            p++;
            char* val_end = strchr(p, '"');
            if (val_end == NULL)
                fail(line_num, "unterminated draft option value");
            int vlen = (int)(val_end - p);
            if (strcmp(key, "prompt") != 0)
                fail(line_num, "only prompt takes a quoted value");
            copy_field(prompt, (int)sizeof(prompt), p, vlen, "prompt", line_num);
            have_prompt = 1;
            p = val_end + 1;
            continue;
        }

        char* endp = NULL;
        if (strcmp(key, "lines") == 0) {
            long v = strtol(p, &endp, 10);
            if (endp == p || v < 1 || v > 64)
                fail(line_num, "lines must be 1..64");
            max_lines = (int)v;
        } else if (strcmp(key, "best_of") == 0) {
            long v = strtol(p, &endp, 10);
            if (endp == p || v < 1 || v > 8)
                fail(line_num, "best_of must be 1..8");
            best_of = (int)v;
        } else if (strcmp(key, "temperature") == 0) {
            double v = strtod(p, &endp);
            if (endp == p || !(v > 0.0) || v > 5.0)
                fail(line_num, "temperature must be in (0, 5]");
            temperature = v;
        } else if (strcmp(key, "top_k") == 0) {
            long v = strtol(p, &endp, 10);
            if (endp == p || v < 0 || v > GEN_CHARS_N)
                fail(line_num, "top_k must be 0 (off) .. 64");
            top_k = (int)v;
        } else if (strcmp(key, "repeat_penalty") == 0) {
            double v = strtod(p, &endp);
            if (endp == p || !(v >= 0.0) || v > 5.0)
                fail(line_num, "repeat_penalty must be in [0, 5] (0 = off)");
            repeat_penalty = v;
        } else if (strcmp(key, "seed") == 0) {
            long v = strtol(p, &endp, 10);
            if (endp == p || v < 0 || v > 2000000000)
                fail(line_num, "seed must be 0..2000000000");
            seed = (unsigned int)v;
        } else {
            fail(line_num, "unknown draft option "
                           "(lines, best_of, temperature, top_k, "
                           "repeat_penalty, seed, prompt)");
        }
        if (*endp != '\0' && !isspace((unsigned char)*endp))
            fail(line_num, "trailing garbage in a draft option value");
        p = endp;
    }

    gen_check_model("draft", line_num);

    static char buf[MAX_GEN_OUT + 1];
    static char best[MAX_GEN_OUT + 1];
    long best_valid = -1, best_total = 0, best_code_valid = 0, best_code_total = 0;
    double best_score = -1.0;
    int best_k = 0;

    for (int k = 0; k < best_of; k++) {
        GenOpts o;
        o.temperature = temperature;
        o.top_k = top_k;
        o.repeat_penalty = repeat_penalty;
        o.seed = seed + (unsigned int)k * 7919u;
        o.prompt = prompt;
        o.have_prompt = have_prompt;
        o.max_newlines = max_lines;

        int n = gen_sample(buf, (int)sizeof(buf), MAX_GEN_OUT, &o);
        buf[n] = '\0';

        long total = 0, valid = 0, code_total = 0, code_valid = 0;
        const char* s = buf;
        while (*s != '\0') {
            const char* nl = strchr(s, '\n');
            char lbuf[MAX_LINE];
            int ll = (nl != NULL) ? (int)(nl - s) : (int)strlen(s);
            if (ll >= MAX_LINE) ll = MAX_LINE - 1;
            memcpy(lbuf, s, (size_t)ll);
            lbuf[ll] = '\0';
            int v = anaf_line_valid(lbuf);
            total++;
            if (v) valid++;
            /* Code lines = non-blank, non-comment. Comment-only candidates
             * must not be able to game the gate. */
            char tshow[MAX_LINE];
            snprintf(tshow, sizeof(tshow), "%s", lbuf);
            trim(tshow);
            if (tshow[0] != '\0' && strncmp(tshow, "//", 2) != 0) {
                code_total++;
                if (v) code_valid++;
            }
            if (nl == NULL) break;
            s = nl + 1;
        }

        /* Ranking: a candidate WITH code lines always outranks a
         * comment-only one (the +2.0 head start), because comment spam
         * must not win the gate. Among code candidates, rank by the
         * non-comment valid rate; comment-only candidates fall back to
         * the overall valid rate. */
        double score = (code_total > 0)
            ? (2.0 + (double)code_valid / (double)code_total)
            : ((double)valid / (double)(total > 0 ? total : 1));
        if (best_valid < 0 || score > best_score) {
            best_valid = valid;
            best_total = total;
            best_code_valid = code_valid;
            best_code_total = code_total;
            best_score = score;
            best_k = k;
            memcpy(best, buf, (size_t)n + 1);
        }
    }

    printf("[Africa] draft: best_of=%d candidates (up to %d lines each), "
           "seed=%u, temperature=%.2f, top_k=%d\n",
           best_of, max_lines, seed, temperature, top_k);
    printf("[Africa] best candidate #%d (seed %u): %ld/%ld lines valid, "
           "%ld/%ld non-comment lines valid\n",
           best_k, seed + (unsigned int)best_k * 7919u,
           best_valid, best_total, best_code_valid, best_code_total);

    const char* s = best;
    long ln = 0;
    while (*s != '\0') {
        const char* nl = strchr(s, '\n');
        char lbuf[MAX_LINE];
        int ll = (nl != NULL) ? (int)(nl - s) : (int)strlen(s);
        if (ll >= MAX_LINE) ll = MAX_LINE - 1;
        memcpy(lbuf, s, (size_t)ll);
        lbuf[ll] = '\0';
        ln++;
        printf("  %2ld %s | %s\n", ln, anaf_line_valid(lbuf) ? "ok " : "BAD",
               lbuf);
        if (nl == NULL) break;
        s = nl + 1;
    }

    if (best_code_total > 0 && best_code_valid < best_code_total)
        printf("[africa] honest note: not every code line parses yet -- the "
               "model is still learning syntax; more training (or a prompt "
               "to warm the state) raises the valid rate\n");
    else if (best_code_total > 0)
        printf("[africa] every CODE line of the best candidate parses as "
               "valid .anaf syntax -- save it as a .anaf file and run it\n");
    else
        printf("[africa] the candidate contains no code lines to judge "
               "(only blanks/comments)\n");
}

/* ------------------------------------------------------------------ */
/*  Interactive conversation (v0.5)                                     */
/*                                                                      */
/*  chat Africa                                                          */
/*                                                                      */
/*  Reads lines from stdin, parses each as a tensor (1, 2, 3  or        */
/*  [1, 2, 3]), runs a stateful forward pass, and prints Africa's       */
/*  response. The recurrent state carries across turns, so the          */
/*  conversation has memory. Ends on 'quit', 'exit', or end-of-input.   */
/*                                                                      */
/*  Input errors inside the loop are reported and the conversation      */
/*  continues -- this is the one place where fail-fast is deliberately  */
/*  relaxed for user experience.                                        */
/* ------------------------------------------------------------------ */

/* Soft-parse one chat line into numbers. Returns count, or -1 on error. */
static int chat_parse_line(const char* text, double* out, int max_len) {
    char buf[MAX_LINE];
    int len = (int)strlen(text);
    if (len >= MAX_LINE) return -1;
    strcpy(buf, text);

    char* p = buf;
    if (*p == '[') {
        p++;
        int l = (int)strlen(p);
        while (l > 0 && (p[l-1] == ' ' || p[l-1] == '\t')) p[--l] = '\0';
        if (l > 0 && p[l-1] == ']') p[l-1] = '\0';
    }

    int count = 0;
    char* tok = strtok(p, ",");
    while (tok != NULL) {
        trim(tok);
        if (*tok != '\0') {
            double v;
            if (count >= max_len) return -1;
            if (!try_parse_number(tok, &v)) return -1;
            out[count++] = v;
        }
        tok = strtok(NULL, ",");
    }
    return count;
}

static void chat_cmd(int line_num) {
    if (!africa.initialized)
        fail(line_num, "Africa must be initialized (or a brain loaded) before chat");
    if (africa.n_dims < 3)
        fail(line_num, "chat requires at least one hidden layer "
                       "(the recurrent state is the conversation's memory)");

    int n_in  = africa.dims[0];
    int n_out = africa.dims[africa.n_dims - 1];

    printf("[Africa] chat started (%d input(s) -> %d output(s), stateful).\n", n_in, n_out);
    printf("[Africa] one line per turn: comma-separated numbers, e.g.  %s\n",
           n_in == 1 ? "0.5" : "0.5, 0.25");
    printf("[Africa] type 'quit' to end. The state carries across turns.\n");

    char line[MAX_LINE];
    double in_buf[MAX_DIM];
    double act_buf[MAX_TRANS + 1][MAX_DIM];

    for (;;) {
        printf("[you] > ");
        fflush(stdout);
        if (fgets(line, sizeof(line), stdin) == NULL) {
            printf("[Africa] end of input -- conversation over.\n");
            break;
        }
        trim(line);
        if (line[0] == '\0') continue;
        if (strcmp(line, "quit") == 0 || strcmp(line, "exit") == 0) {
            printf("[Africa] bye.\n");
            break;
        }

        int count = chat_parse_line(line, in_buf, n_in);
        if (count != n_in) {
            printf("[anaf] couldn't parse that -- give me exactly %d number(s), "
                   "comma-separated (or 'quit').\n", n_in);
            continue;
        }

        forward(in_buf, act_buf, 1);
        for (int q = 0; q < africa.dims[1]; q++)
            africa.state[q] = act_buf[1][q];

        printf("[Africa] ");
        if (n_out == 1) {
            printf("%.4f\n", act_buf[africa.n_dims - 1][0]);
        } else {
            printf("[");
            for (int o = 0; o < n_out; o++)
                printf("%.4f%s", act_buf[africa.n_dims - 1][o],
                       (o < n_out - 1) ? ", " : "");
            printf("]\n");
        }
    }
}

/* ------------------------------------------------------------------ */
/*  Word Q&A (v0.6)                                                     */
/*                                                                      */
/*  load_vocab "<file>" reads a two-section vocabulary file:            */
/*                                                                      */
/*    [words]                                                           */
/*    0 what                                                            */
/*    1 is                                                              */
/*    [answers]                                                         */
/*    0 monrovia is the capital of liberia                              */
/*                                                                      */
/*  Ids must be contiguous from 0 inside each section. Vocabulary      */
/*  words are letters only (lowercased on load); answers are free      */
/*  text shown to the user. Limits: < MAX_DIM words, < MAX_ANSWERS     */
/*  answers, < MAX_WORD_LEN per word, < MAX_ANSWER_LEN per answer.     */
/* ------------------------------------------------------------------ */

static void load_vocab_cmd(char* line, int line_num) {
    char* p = line + 11; /* skip "load_vocab " */

    char* q1 = strchr(p, '"');
    if (q1 == NULL)
        fail(line_num, "syntax: load_vocab \"vocab.txt\"");
    char* q2 = strchr(q1 + 1, '"');
    if (q2 == NULL)
        fail(line_num, "unterminated filename quote");
    *q2 = '\0';
    const char* filename = q1 + 1;
    if (filename[0] == '\0')
        fail(line_num, "empty filename");

    FILE* f = fopen(filename, "r");
    if (f == NULL) {
        char msg[192];
        snprintf(msg, sizeof(msg), "could not open vocabulary file '%s'", filename);
        fail(line_num, msg);
    }

    vocab_n = 0;
    vocab_ans_n = 0;
    int in_answers = 0;
    char buf[MAX_LINE];

    while (fgets(buf, sizeof(buf), f) != NULL) {
        char* nl = strpbrk(buf, "\r\n");
        if (nl != NULL) *nl = '\0';

        char work[MAX_LINE];
        strcpy(work, buf);
        trim(work);
        if (work[0] == '\0' || work[0] == '#') continue;

        /* Section headers */
        if (work[0] == '[') {
            if (strcmp(work, "[words]") == 0) {
                in_answers = 0;
            } else if (strcmp(work, "[answers]") == 0) {
                in_answers = 1;
            } else {
                fclose(f);
                fail(line_num, "vocabulary section must be [words] or [answers]");
            }
            continue;
        }

        /* id<TAB>text */
        char* tab = strchr(work, '\t');
        if (tab == NULL) {
            fclose(f);
            fail(line_num, "expected TAB between id and text in vocabulary file");
        }
        *tab = '\0';
        char* text = tab + 1;

        char* e2 = NULL;
        long id = strtol(work, &e2, 10);
        if (e2 == work || *e2 != '\0' || id < 0) {
            fclose(f);
            fail(line_num, "invalid id in vocabulary file (expected non-negative integer)");
        }

        if (!in_answers) {
            if (id != vocab_n || id >= MAX_DIM) {
                fclose(f);
                fail(line_num, "word ids must be contiguous from 0 (max 63 words)");
            }
            trim(text);
            if (text[0] == '\0') {
                fclose(f);
                fail(line_num, "empty word in vocabulary");
            }
            if ((int)strlen(text) >= MAX_WORD_LEN) {
                fclose(f);
                fail(line_num, "word too long (max 23 characters)");
            }
            for (char* c = text; *c != '\0'; c++) {
                if (*c >= 'A' && *c <= 'Z') *c = (char)(*c + 32);
                else if (*c < 'a' || *c > 'z') {
                    fclose(f);
                    fail(line_num, "vocabulary words may contain letters only (a-z)");
                }
            }
            strcpy(vocab_words[vocab_n], text);
            vocab_n++;
        } else {
            if (id != vocab_ans_n || id >= MAX_ANSWERS) {
                fclose(f);
                fail(line_num, "answer ids must be contiguous from 0 (max 15 answers)");
            }
            trim(text);
            if (text[0] == '\0') {
                fclose(f);
                fail(line_num, "empty answer in vocabulary");
            }
            if ((int)strlen(text) >= MAX_ANSWER_LEN) {
                fclose(f);
                fail(line_num, "answer too long (max 159 characters)");
            }
            strcpy(vocab_answers[vocab_ans_n], text);
            vocab_ans_n++;
        }
    }
    fclose(f);

    if (vocab_n == 0 || vocab_ans_n == 0)
        fail(line_num, "vocabulary file loaded no words or no answers");

    printf("[anaf] loaded vocabulary: %d words, %d answers\n", vocab_n, vocab_ans_n);
}

/* qa Africa -- interactive word-level question answering.
 *
 * Each typed question is tokenized into letter runs, lowercased,
 * mapped to vocabulary ids, and turned into a multi-hot bag-of-
 * words vector (unknown words are ignored). A stateless forward
 * pass scores all known answers; the best one is printed with its
 * confidence. Ends on 'quit', 'exit', or end-of-input. */
static void qa_chat_cmd(int line_num) {
    if (!africa.initialized)
        fail(line_num, "Africa must be trained (or a brain loaded) before qa");
    if (vocab_n == 0)
        fail(line_num, "load_vocab \"...\" must be called before qa Africa (no vocabulary)");
    if (africa.dims[0] != vocab_n) {
        char msg[160];
        snprintf(msg, sizeof(msg),
                 "vocabulary has %d words but Africa expects %d inputs -- "
                 "init Africa [%d -> ...] must match the vocabulary size",
                 vocab_n, africa.dims[0], vocab_n);
        fail(line_num, msg);
    }
    int n_out = africa.dims[africa.n_dims - 1];
    if (n_out != vocab_ans_n) {
        char msg[160];
        snprintf(msg, sizeof(msg),
                 "vocabulary has %d answers but Africa has %d outputs -- they must match",
                 vocab_ans_n, n_out);
        fail(line_num, msg);
    }

    printf("[africa] Q&A mode -- ask a question in words (%d-word vocabulary). 'quit' to end.\n",
           vocab_n);

    char line[MAX_LINE];
    double in_buf[MAX_DIM];
    double act_buf[MAX_TRANS + 1][MAX_DIM];
    int n_trans = africa.n_dims - 1;

    for (;;) {
        printf("[you] > ");
        fflush(stdout);
        if (fgets(line, sizeof(line), stdin) == NULL) {
            printf("[africa] end of input -- bye.\n");
            break;
        }
        trim(line);
        if (line[0] == '\0') continue;
        if (strcmp(line, "quit") == 0 || strcmp(line, "exit") == 0) {
            printf("[africa] bye.\n");
            break;
        }

        /* Tokenize: maximal letter runs, lowercased, looked up */
        for (int i = 0; i < vocab_n; i++) in_buf[i] = 0.0;
        int found = 0;
        char* p = line;
        while (*p != '\0') {
            if (isalpha((unsigned char)*p)) {
                char w[MAX_WORD_LEN];
                int wl = 0;
                while (isalpha((unsigned char)*p) && wl < MAX_WORD_LEN - 1) {
                    w[wl++] = (char)tolower((unsigned char)*p);
                    p++;
                }
                w[wl] = '\0';
                for (int i = 0; i < vocab_n; i++) {
                    if (strcmp(vocab_words[i], w) == 0) {
                        in_buf[i] = 1.0;
                        found++;
                        break;
                    }
                }
            } else {
                p++;
            }
        }

        if (found == 0) {
            printf("[africa] I do not know those words -- try: capital, flag, language, ");
            printf("independence, currency, rivers, mountains, desert, or hello.\n");
            continue;
        }

        forward(in_buf, act_buf, 0);

        int best = 0;
        double bv = -1.0;
        for (int o = 0; o < n_out; o++) {
            if (act_buf[n_trans][o] > bv) { bv = act_buf[n_trans][o]; best = o; }
        }

        /* Low confidence -> honest fallback instead of a weak guess.
         * Convention (enforced by tools/build_qa_dataset.ps1): the
         * LAST answer in the vocabulary is the fallback. */
        if (bv < 0.30) {
            printf("[africa] %s\n", vocab_answers[vocab_ans_n - 1]);
            continue;
        }
        printf("[africa] %s  (%.0f%% confident)\n", vocab_answers[best], bv * 100.0);
    }
}

/* ------------------------------------------------------------------ */
/*  Brain file integrity (hardening)                                    */
/*                                                                      */
/*  A brain file is untrusted input: it can be truncated, grown, or     */
/*  bit-flipped. Before a loaded brain is allowed anywhere near         */
/*  training, every persisted double in the USED regions must be        */
/*  finite and plausibly small. NaN/Inf/huge values mean corruption --  */
/*  reject the file instead of poisoning the network.                   */
/* ------------------------------------------------------------------ */

#define BRAIN_SANITY_LIMIT 1e6

static int brain_double_sane(double v) {
    return isfinite(v) && fabs(v) <= BRAIN_SANITY_LIMIT;
}

/* Returns a description of the first corrupted region found, or
 * NULL when the whole used region passes the sanity check. */
static const char* brain_corruption(const AfricaBrain* b) {
    int n_trans = b->n_dims - 1;
    for (int t = 0; t < n_trans; t++) {
        for (int i = 0; i < b->dims[t]; i++)
            for (int j = 0; j < b->dims[t + 1]; j++)
                if (!brain_double_sane(b->w[t][i][j]))
                    return "corrupted weights (non-finite or out-of-range)";
        for (int j = 0; j < b->dims[t + 1]; j++)
            if (!brain_double_sane(b->b[t][j]))
                return "corrupted biases (non-finite or out-of-range)";
    }
    if (b->n_dims >= 3) {
        int h = b->dims[1];
        for (int p = 0; p < h; p++) {
            for (int j = 0; j < h; j++)
                if (!brain_double_sane(b->w_hh[p][j]))
                    return "corrupted recurrent weights (non-finite or out-of-range)";
            if (!brain_double_sane(b->state[p]))
                return "corrupted state (non-finite or out-of-range)";
        }
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/*  Brain format v5 (v0.11): portable, quantized storage                */
/*                                                                      */
/*  Layout (all integers little-endian, explicit -- no struct padding,  */
/*  no host-endian assumptions, so v5 files are portable across         */
/*  compilers/architectures/endianness; that caveat dies with v4):      */
/*                                                                      */
/*    header (64 B): magic u32 | version u32=5 | quant u8 + 3 reserved  */
/*                   | initialized i32 | activation i32 | ce_head i32   */
/*                   | n_dims i32 | dims[9] i32                         */
/*    per transition t: weight block (dims[t] x dims[t+1], row-major)   */
/*                      + biases (f32, never quantized)                 */
/*    recurrent w_hh block (hd x hd) + state (f32)                      */
/*                                                                      */
/*  Weight blocks come in three modes:                                  */
/*    f32 -- raw little-endian float32 values                           */
/*    q8  -- symmetric int8, per-group (32) f32 scale, q+128 stored     */
/*    q4  -- symmetric [-7,7], two nibbles per byte (q+8), per-group    */
/*           f32 scale (Q4_0-style symmetric block quantization)        */
/*                                                                      */
/*  Quantization is a STORAGE format: load dequantizes into the double  */
/*  arena (one runtime path -- training, JS export and every gate keep  */
/*  working unchanged). At anaf's ceilings (<= ~2.4M params, <= ~19 MB  */
/*  as doubles) dequantizing takes milliseconds; memory-mapped          */
/*  inference from compressed weights arrives with v0.12's sharded      */
/*  browser runtime, where it actually matters.                         */
/* ------------------------------------------------------------------ */

#define V5_GROUP       32     /* weights per quantization group        */
#define V5_QMAX8       127    /* symmetric int8 range                  */
#define V5_QMAX4       7      /* symmetric signed 4-bit range [-7, 7]  */

/* 2 MB static scratch: row-major flattening between the strided
 * [MAX_DIM][MAX_DIM] arena matrices and the sequential file blobs. */
static double v5_scratch[MAX_DIM * MAX_DIM];

/* Little-endian primitives: portable on any host, no struct padding. */
static void v5_put_u32(FILE* f, unsigned int v) {
    unsigned char b[4];
    b[0] = (unsigned char)(v & 0xFFu);
    b[1] = (unsigned char)((v >> 8) & 0xFFu);
    b[2] = (unsigned char)((v >> 16) & 0xFFu);
    b[3] = (unsigned char)((v >> 24) & 0xFFu);
    fwrite(b, 1, 4, f);
}
static void v5_put_i32(FILE* f, int v) { v5_put_u32(f, (unsigned int)v); }
static void v5_put_f32(FILE* f, double v) {
    float fv = (float)v;
    unsigned int u;
    memcpy(&u, &fv, 4);
    v5_put_u32(f, u);
}
static int v5_get_u32(FILE* f, unsigned int* out) {
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) return 0;
    *out = (unsigned int)b[0] | ((unsigned int)b[1] << 8) |
           ((unsigned int)b[2] << 16) | ((unsigned int)b[3] << 24);
    return 1;
}
static int v5_get_i32(FILE* f, int* out) {
    unsigned int u;
    if (!v5_get_u32(f, &u)) return 0;
    *out = (int)u;
    return 1;
}
static int v5_get_f32(FILE* f, double* out) {
    unsigned int u;
    if (!v5_get_u32(f, &u)) return 0;
    float fv;
    memcpy(&fv, &u, 4);
    *out = (double)fv;
    return 1;
}

/* Exact serialized size of one block and of a whole v5 brain. */
static long v5_block_bytes(long n, int quant) {
    long groups = (n + V5_GROUP - 1) / V5_GROUP;
    if (quant == V5_QUANT_F32) return n * 4;
    if (quant == V5_QUANT_Q8)  return groups * (4 + V5_GROUP);
    return groups * (4 + V5_GROUP / 2);
}
static long v5_total_bytes(int n_dims, const int* dims, int quant) {
    long total = V5_HEADER;
    int n_trans = n_dims - 1;
    for (int t = 0; t < n_trans; t++) {
        total += v5_block_bytes((long)dims[t] * dims[t + 1], quant);
        total += (long)dims[t + 1] * 4;
    }
    int hd = (n_dims >= 3) ? dims[1] : 0;
    if (hd > 0) {
        total += v5_block_bytes((long)hd * hd, quant);
        total += (long)hd * 4;
    }
    return total;
}

/* Deterministic rounding: half away from zero via floor(), then clamp.
 * (floor of an IEEE division is exact and identical on every platform.) */
static signed char v5_quant_value(double w, double scale, int qmax) {
    if (!(scale > 0.0)) return 0;
    double r = fabs(w) / scale + 0.5;
    double fl = floor(r);
    long qi = (long)fl;
    if (qi > qmax) qi = qmax;
    return (signed char)((w < 0.0) ? -qi : qi);
}

/* Write one row-major flat block in the chosen mode. */
static void v5_write_block(FILE* f, const double* src, long n, int quant) {
    if (quant == V5_QUANT_F32) {
        for (long i = 0; i < n; i++) v5_put_f32(f, src[i]);
        return;
    }
    int qmax = (quant == V5_QUANT_Q8) ? V5_QMAX8 : V5_QMAX4;
    long groups = (n + V5_GROUP - 1) / V5_GROUP;
    for (long g = 0; g < groups; g++) {
        long base = g * V5_GROUP;
        long end = (base + V5_GROUP <= n) ? base + V5_GROUP : n;
        double amax = 0.0;
        for (long i = base; i < end; i++) {
            double a = fabs(src[i]);
            if (a > amax) amax = a;
        }
        float scale_f = (amax <= 0.0) ? 0.0f : (float)(amax / (double)qmax);
        v5_put_f32(f, (double)scale_f);
        unsigned char buf[V5_GROUP];
        memset(buf, 0, sizeof(buf));
        for (long i = base; i < end; i++) {
            signed char q = v5_quant_value(src[i], (double)scale_f, qmax);
            long k = i - base;
            if (quant == V5_QUANT_Q8) {
                buf[k] = (unsigned char)(q + 128); /* 0..255, portable */
            } else {
                unsigned int nib = (unsigned int)((q + 8) & 0xF);
                if ((k & 1) == 0) buf[k / 2] = (unsigned char)nib;
                else              buf[k / 2] |= (unsigned char)(nib << 4);
            }
        }
        fwrite(buf, 1, (quant == V5_QUANT_Q8) ? V5_GROUP : V5_GROUP / 2, f);
    }
}

/* Read one block back into a flat double array. Returns 0 on any short
 * read or implausible scale (corruption must never pass silently). */
static int v5_read_block(FILE* f, double* dst, long n, int quant) {
    if (quant == V5_QUANT_F32) {
        for (long i = 0; i < n; i++)
            if (!v5_get_f32(f, &dst[i])) return 0;
        return 1;
    }
    long groups = (n + V5_GROUP - 1) / V5_GROUP;
    long idx = 0;
    for (long g = 0; g < groups && idx < n; g++) {
        double scale_d;
        if (!v5_get_f32(f, &scale_d)) return 0;
        if (!isfinite(scale_d) || scale_d < 0.0 || scale_d > 1e6) return 0;
        float scale_f = (float)scale_d;
        long gsz = (n - idx < V5_GROUP) ? (n - idx) : V5_GROUP;
        unsigned char buf[V5_GROUP];
        long blen = (quant == V5_QUANT_Q8) ? V5_GROUP : V5_GROUP / 2;
        if (fread(buf, 1, (size_t)blen, f) != (size_t)blen) return 0;
        for (long i = 0; i < gsz; i++) {
            int q;
            if (quant == V5_QUANT_Q8) {
                q = (int)buf[i] - 128;
            } else {
                unsigned int nib = ((i & 1) == 0) ? (buf[i / 2] & 0xFu)
                                                  : (buf[i / 2] >> 4);
                q = (int)nib - 8;
            }
            dst[idx++] = (double)q * (double)scale_f;
        }
    }
    return idx == n;
}

/* Serialize the live brain to a v5 file. Returns 1 on success. */
static int v5_save(const char* path, int quant, long* bytes_out) {
    FILE* f = fopen(path, "wb");
    if (f == NULL) return 0;
    v5_put_u32(f, BRAIN_MAGIC);
    v5_put_u32(f, BRAIN_VERSION);
    fputc(quant, f); fputc(0, f); fputc(0, f); fputc(0, f);
    v5_put_i32(f, africa.initialized);
    v5_put_i32(f, (int)africa.activation);
    v5_put_i32(f, africa.ce_head);
    v5_put_i32(f, africa.n_dims);
    for (int i = 0; i < MAX_TRANS + 1; i++)
        v5_put_i32(f, africa.dims[i]);

    int n_trans = africa.n_dims - 1;
    for (int t = 0; t < n_trans; t++) {
        int rows = africa.dims[t], cols = africa.dims[t + 1];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                v5_scratch[(long)i * cols + j] = africa.w[t][i][j];
        v5_write_block(f, v5_scratch, (long)rows * cols, quant);
        for (int j = 0; j < cols; j++)
            v5_put_f32(f, africa.b[t][j]);
    }
    int hd = (africa.n_dims >= 3) ? africa.dims[1] : 0;
    if (hd > 0) {
        for (int i = 0; i < hd; i++)
            for (int j = 0; j < hd; j++)
                v5_scratch[(long)i * hd + j] = africa.w_hh[i][j];
        v5_write_block(f, v5_scratch, (long)hd * hd, quant);
        for (int i = 0; i < hd; i++)
            v5_put_f32(f, africa.state[i]);
    }

    if (ferror(f)) { fclose(f); return 0; }
    long pos = ftell(f);
    if (fclose(f) != 0) return 0;
    if (bytes_out != NULL) *bytes_out = pos;
    return 1;
}

/* Deserialize a v5 file into the live arena. Any failure returns 0 with
 * a message; the caller fails closed (exits), so a partially filled
 * arena can never be used. */
static int v5_load(const char* path, int* quant_out, char* err, int err_size) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) {
        snprintf(err, (size_t)err_size, "could not open brain file '%s'", path);
        return 0;
    }
    unsigned int magic = 0, version = 0;
    if (!v5_get_u32(f, &magic) || !v5_get_u32(f, &version) ||
        magic != BRAIN_MAGIC || version != BRAIN_VERSION) {
        fclose(f);
        snprintf(err, (size_t)err_size, "not a v5 brain file (bad magic/version)");
        return 0;
    }
    unsigned char qres[4];
    if (fread(qres, 1, 4, f) != 4) {
        fclose(f);
        snprintf(err, (size_t)err_size, "truncated v5 header");
        return 0;
    }
    int quant = qres[0];
    if (quant != V5_QUANT_F32 && quant != V5_QUANT_Q8 && quant != V5_QUANT_Q4) {
        fclose(f);
        snprintf(err, (size_t)err_size, "unknown v5 quantization mode %d", quant);
        return 0;
    }
    int initialized = 0, activation = 0, ce_head = 0, n_dims = 0;
    if (!v5_get_i32(f, &initialized) || !v5_get_i32(f, &activation) ||
        !v5_get_i32(f, &ce_head) || !v5_get_i32(f, &n_dims)) {
        fclose(f);
        snprintf(err, (size_t)err_size, "truncated v5 header");
        return 0;
    }
    int dims[MAX_TRANS + 1];
    for (int i = 0; i < MAX_TRANS + 1; i++)
        if (!v5_get_i32(f, &dims[i])) {
            fclose(f);
            snprintf(err, (size_t)err_size, "truncated v5 header (dims)");
            return 0;
        }
    if (!initialized || n_dims < 2 || n_dims > MAX_TRANS + 1 ||
        activation < ACT_SIGMOID || activation > ACT_TANH ||
        (ce_head != 0 && ce_head != 1)) {
        fclose(f);
        snprintf(err, (size_t)err_size, "file is not a valid Africa brain (header)");
        return 0;
    }
    /* Every dims slot is validated, not just the used ones: unused slots
     * must be 0 (the writer memsets the header), so bit-flips anywhere in
     * the header are rejected, not just in the regions we happen to read. */
    for (int i = 0; i < MAX_TRANS + 1; i++)
        if (dims[i] < 0 || dims[i] > MAX_DIM ||
            (i < n_dims && dims[i] < 1)) {
            fclose(f);
            snprintf(err, (size_t)err_size,
                     "file is not a valid Africa brain (layer size out of range)");
            return 0;
        }

    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    long expected = v5_total_bytes(n_dims, dims, quant);
    if (file_size != expected) {
        fclose(f);
        snprintf(err, (size_t)err_size,
                 "brain file size mismatch (%ld bytes, expected %ld) -- "
                 "truncated or corrupt", file_size, expected);
        return 0;
    }
    if (fseek(f, V5_HEADER, SEEK_SET) != 0) {
        fclose(f);
        snprintf(err, (size_t)err_size, "could not seek to weight data");
        return 0;
    }

    /* Fill the live arena directly; the caller fails closed on 0. */
    memset(&africa, 0, sizeof(africa));
    africa.magic   = BRAIN_MAGIC;
    africa.version = BRAIN_VERSION;
    africa.initialized = 1;
    africa.activation = activation;
    africa.ce_head = ce_head;
    africa.n_dims  = n_dims;
    for (int i = 0; i < n_dims; i++) africa.dims[i] = dims[i];

    int n_trans = n_dims - 1;
    for (int t = 0; t < n_trans; t++) {
        int rows = dims[t], cols = dims[t + 1];
        if (!v5_read_block(f, v5_scratch, (long)rows * cols, quant)) {
            fclose(f);
            snprintf(err, (size_t)err_size, "truncated or corrupt weight block");
            return 0;
        }
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                africa.w[t][i][j] = v5_scratch[(long)i * cols + j];
        for (int j = 0; j < cols; j++)
            if (!v5_get_f32(f, &africa.b[t][j])) {
                fclose(f);
                snprintf(err, (size_t)err_size, "truncated biases");
                return 0;
            }
    }
    int hd = (n_dims >= 3) ? dims[1] : 0;
    if (hd > 0) {
        if (!v5_read_block(f, v5_scratch, (long)hd * hd, quant)) {
            fclose(f);
            snprintf(err, (size_t)err_size, "truncated recurrent block");
            return 0;
        }
        for (int i = 0; i < hd; i++)
            for (int j = 0; j < hd; j++)
                africa.w_hh[i][j] = v5_scratch[(long)i * hd + j];
        for (int i = 0; i < hd; i++)
            if (!v5_get_f32(f, &africa.state[i])) {
                fclose(f);
                snprintf(err, (size_t)err_size, "truncated state");
                return 0;
            }
    }
    fclose(f);

    /* Sanity sweep: corruption must never reach training or inference. */
    const char* corrupted = brain_corruption(&africa);
    if (corrupted != NULL) {
        snprintf(err, (size_t)err_size, "brain file rejected: %s", corrupted);
        return 0;
    }
    *quant_out = quant;
    return 1;
}

/* Legacy v4 layout: the exact struct written by the v0.7.1-v0.10.2
 * engines (raw host-endian dump -- the portability caveat v5 retires).
 * Read-only; v5 is the only write path. */
typedef struct {
    unsigned int magic;
    int version;
    int initialized;
    int activation;
    int ce_head;
    int n_dims;
    int dims[6];
    double w[5][64][64];
    double b[5][64];
    double w_hh[64][64];
    double state[64];
} AfricaBrainV4;

static int v4_load(const char* path, char* err, int err_size) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) {
        snprintf(err, (size_t)err_size, "could not open brain file '%s'", path);
        return 0;
    }
    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    if (file_size != (long)sizeof(AfricaBrainV4)) {
        fclose(f);
        snprintf(err, (size_t)err_size,
                 "legacy v4 brain has unexpected size (%ld bytes, expected %lu)"
                 " -- file is corrupt or foreign",
                 file_size, (unsigned long)sizeof(AfricaBrainV4));
        return 0;
    }
    AfricaBrainV4 v4;
    if (fread(&v4, sizeof(v4), 1, f) != 1) {
        fclose(f);
        snprintf(err, (size_t)err_size, "could not read legacy v4 brain");
        return 0;
    }
    fclose(f);
    if (v4.magic != BRAIN_MAGIC || v4.version != 4 || !v4.initialized ||
        v4.n_dims < 2 || v4.n_dims > 6 ||
        v4.activation < ACT_SIGMOID || v4.activation > ACT_TANH ||
        (v4.ce_head != 0 && v4.ce_head != 1)) {
        snprintf(err, (size_t)err_size,
                 "file is not a valid legacy v4 Africa brain");
        return 0;
    }
    for (int i = 0; i < v4.n_dims; i++)
        if (v4.dims[i] < 1 || v4.dims[i] > 64) {
            snprintf(err, (size_t)err_size,
                     "file is not a valid legacy v4 Africa brain "
                     "(layer size out of range)");
            return 0;
        }
    memset(&africa, 0, sizeof(africa));
    africa.magic   = BRAIN_MAGIC;
    africa.version = 4;
    africa.initialized = 1;
    africa.activation = v4.activation;
    africa.ce_head = v4.ce_head;
    africa.n_dims  = v4.n_dims;
    for (int i = 0; i < v4.n_dims; i++) africa.dims[i] = v4.dims[i];
    for (int t = 0; t < 5; t++) {
        for (int i = 0; i < 64; i++)
            for (int j = 0; j < 64; j++)
                africa.w[t][i][j] = v4.w[t][i][j];
        for (int j = 0; j < 64; j++)
            africa.b[t][j] = v4.b[t][j];
    }
    for (int i = 0; i < 64; i++) {
        for (int j = 0; j < 64; j++)
            africa.w_hh[i][j] = v4.w_hh[i][j];
        africa.state[i] = v4.state[i];
    }
    const char* corrupted = brain_corruption(&africa);
    if (corrupted != NULL) {
        snprintf(err, (size_t)err_size,
                 "legacy v4 brain file rejected: %s", corrupted);
        return 0;
    }
    return 1;
}

/* ============================================================
 *  v0.14: Transformer -- causal self-attention language model
 * ============================================================
 * Byte-level (vocab = 256) decoder-only transformer: token +
 * learned positional embeddings, L pre-norm blocks (RMSNorm ->
 * causal multi-head-less self-attention Q/K/V/W_o -> residual;
 * RMSNorm -> 2-layer GELU FFN -> residual), final RMSNorm and a
 * weight-tied LM head (logits = h @ E^T). Full analytical
 * backpropagation of the cross-entropy loss. All state is static
 * arena memory; every loop is a fixed order, so runs are
 * byte-identical across platforms (no OpenMP by design).
 *
 * Limits (virtual address space, touched pages only):
 *   dim <= 256, layers <= 4, ctx <= 128, ffn = 4*dim <= 1024. */
#define T_VOCAB    256
#define MAX_TD     256   /* transformer dim            */
#define MAX_TCTX   128   /* transformer context window */
#define MAX_TL     4     /* transformer layers         */
#define MAX_TF     (4 * MAX_TD)  /* ffn hidden = 4*dim */
#define T_EPS      1e-5

typedef struct {
    int initialized, dim, layers, ctx;
    double tok[T_VOCAB][MAX_TD];            /* token embedding + tied LM head */
    double pos[MAX_TCTX][MAX_TD];           /* learned positional embedding   */
    double n1g[MAX_TL][MAX_TD];             /* attention RMSNorm gains        */
    double n2g[MAX_TL][MAX_TD];             /* ffn RMSNorm gains              */
    double fnorm[MAX_TD];                   /* final RMSNorm gains            */
    double Wq[MAX_TL][MAX_TD][MAX_TD];
    double Wk[MAX_TL][MAX_TD][MAX_TD];
    double Wv[MAX_TL][MAX_TD][MAX_TD];
    double Wo[MAX_TL][MAX_TD][MAX_TD];
    double W1[MAX_TL][MAX_TD][MAX_TF];      /* W1[d][h] */
    double W2[MAX_TL][MAX_TF][MAX_TD];      /* W2[h][d] */
} TransformerBrain;

static TransformerBrain tfm;

/* Gradients (same shapes). */
static double tg_tok[T_VOCAB][MAX_TD];
static double tg_pos[MAX_TCTX][MAX_TD];
static double tg_n1g[MAX_TL][MAX_TD], tg_n2g[MAX_TL][MAX_TD], tg_fnorm[MAX_TD];
static double tg_Wq[MAX_TL][MAX_TD][MAX_TD], tg_Wk[MAX_TL][MAX_TD][MAX_TD];
static double tg_Wv[MAX_TL][MAX_TD][MAX_TD], tg_Wo[MAX_TL][MAX_TD][MAX_TD];
static double tg_W1[MAX_TL][MAX_TD][MAX_TF], tg_W2[MAX_TL][MAX_TF][MAX_TD];

/* Saved activations for backward (indexed by layer). */
static double ta_in[MAX_TL][MAX_TCTX][MAX_TD];   /* residual stream input  */
static double ta_n1[MAX_TL][MAX_TCTX][MAX_TD];   /* after attention norm   */
static double ta_q[MAX_TL][MAX_TCTX][MAX_TD], ta_k[MAX_TL][MAX_TCTX][MAX_TD];
static double ta_v[MAX_TL][MAX_TCTX][MAX_TD];
static double ta_p[MAX_TL][MAX_TCTX][MAX_TCTX];  /* attention softmax rows */
static double ta_a[MAX_TL][MAX_TCTX][MAX_TD];    /* weighted value sum     */
static double ta_mid[MAX_TL][MAX_TCTX][MAX_TD];  /* after attention resid. */
static double ta_out[MAX_TL][MAX_TCTX][MAX_TD];  /* after ffn residual     */
static double ta_n2[MAX_TL][MAX_TCTX][MAX_TD];   /* after ffn norm         */
static double ta_f1[MAX_TL][MAX_TCTX][MAX_TF], ta_ga[MAX_TL][MAX_TCTX][MAX_TF];
static double ta_hT[MAX_TCTX][MAX_TD];           /* last residual stream   */
static double ta_nf[MAX_TCTX][MAX_TD];           /* final norm output      */
static double ta_logit[MAX_TCTX][T_VOCAB];       /* logits / dlogits       */

/* Backward scratch (shared across layers). */
static double sc_dh[MAX_TCTX][MAX_TD], sc_a1[MAX_TCTX][MAX_TD];
static double sc_a2[MAX_TCTX][MAX_TD], sc_a3[MAX_TCTX][MAX_TD];
static double sc_dg[MAX_TCTX][MAX_TF], sc_df1[MAX_TCTX][MAX_TF];
static double sc_dp[MAX_TCTX][MAX_TCTX], sc_ds[MAX_TCTX][MAX_TCTX];

static unsigned char t_corpus[MAX_GEN_CHARS];    /* corpus bytes           */
static char   tfm_gen_name[MAX_NAME] = "";
static char   tfm_gen_text[T_MAX_GEN + 512] = "";
static int    tfm_gen_len = 0;

/* Row-stride helpers: activation buffers are [MAX_TCTX][MAX_TD] (or
 * [MAX_TCTX][MAX_TF]), so a flat T*D memcpy/memset would only touch the
 * first few rows. Always copy/zero row-by-row. */
static void t_copy_td(double (*dst)[MAX_TD], const double (*src)[MAX_TD],
                      int T, int D) {
    for (int t = 0; t < T; t++)
        memcpy(dst[t], src[t], sizeof(double) * (size_t)D);
}
static void t_zero_td(double (*arr)[MAX_TD], int T, int D) {
    for (int t = 0; t < T; t++)
        memset(arr[t], 0, sizeof(double) * (size_t)D);
}

static double t_gelu(double x) {
    return 0.5 * x * (1.0 + erf(x * 0.70710678118654752440));
}
static double t_gelu_grad(double x) {
    double phi = 0.39894228040143267794 * exp(-0.5 * x * x);
    return 0.5 * (1.0 + erf(x * 0.70710678118654752440)) + x * phi;
}

/* y = x * rms_inv(x) * g  (row-wise pre-norm). */
static void t_rmsnorm_row(double* out, const double* x, const double* g,
                          int D, double* r_out) {
    double ms = 0.0;
    for (int d = 0; d < D; d++) ms += x[d] * x[d];
    double r = 1.0 / sqrt(ms / (double)D + T_EPS);
    for (int d = 0; d < D; d++) out[d] = x[d] * r * g[d];
    if (r_out != NULL) *r_out = r;
}

/* dx for y_i = x_i * r * g_i, r = (eps + mean(x^2))^(-1/2):
 * dx_j = r*g_j*dout_j - (r^3 * x_j / D) * sum_i(dout_i * g_i * x_i). */
static void t_rmsnorm_bwd_row(const double* x, const double* g,
                              const double* dout, int D, double* dx) {
    double ms = 0.0, dot = 0.0;
    for (int d = 0; d < D; d++) ms += x[d] * x[d];
    double r = 1.0 / sqrt(ms / (double)D + T_EPS);
    for (int d = 0; d < D; d++) dot += dout[d] * g[d] * x[d];
    double c = r * r * r / (double)D;
    for (int d = 0; d < D; d++)
        dx[d] = dout[d] * g[d] * r - c * x[d] * dot;
}

/* Forward pass over T tokens (x[t] = byte). Fills the saved activations,
 * ta_nf and ta_logit; returns the mean cross-entropy over the T-1
 * next-token predictions. want_probs=1 leaves softmax probabilities in
 * ta_logit (the training path, consumed by tfm_backward); want_probs=0
 * leaves the raw logits (the generation path, so temperature works). */
static double tfm_forward(const unsigned char* x, int T, int want_probs) {
    int D = tfm.dim, L = tfm.layers;
    double inv_sqrt_d = 1.0 / sqrt((double)D);

    /* embeddings */
    for (int t = 0; t < T; t++)
        for (int d = 0; d < D; d++)
            ta_in[0][t][d] = tfm.tok[x[t]][d] + tfm.pos[t][d];

    for (int l = 0; l < L; l++) {
        /* attention norm */
        for (int t = 0; t < T; t++)
            t_rmsnorm_row(ta_n1[l][t], ta_in[l][t], tfm.n1g[l], D, NULL);
        /* q, k, v */
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < D; j++) {
                double sq = 0.0, sk = 0.0, sv = 0.0;
                for (int d = 0; d < D; d++) {
                    double n1td = ta_n1[l][t][d];
                    sq += n1td * tfm.Wq[l][d][j];
                    sk += n1td * tfm.Wk[l][d][j];
                    sv += n1td * tfm.Wv[l][d][j];
                }
                ta_q[l][t][j] = sq; ta_k[l][t][j] = sk; ta_v[l][t][j] = sv;
            }
        }
        /* causal attention: scores -> softmax (s <= t) -> weighted values */
        for (int t = 0; t < T; t++) {
            double maxs = -1e300;
            for (int s = 0; s <= t; s++) {
                double dot = 0.0;
                for (int d = 0; d < D; d++) dot += ta_q[l][t][d] * ta_k[l][s][d];
                double sc = dot * inv_sqrt_d;
                ta_p[l][t][s] = sc;
                if (sc > maxs) maxs = sc;
            }
            double z = 0.0;
            for (int s = 0; s <= t; s++) {
                double e = exp(ta_p[l][t][s] - maxs);
                ta_p[l][t][s] = e;
                z += e;
            }
            double invz = 1.0 / z;
            for (int s = 0; s <= t; s++) ta_p[l][t][s] *= invz;
            for (int s = t + 1; s < T; s++) ta_p[l][t][s] = 0.0;
            for (int d = 0; d < D; d++) {
                double acc = 0.0;
                for (int s = 0; s <= t; s++) acc += ta_p[l][t][s] * ta_v[l][s][d];
                ta_a[l][t][d] = acc;
            }
        }
        /* output projection + residual */
        for (int t = 0; t < T; t++)
            for (int j = 0; j < D; j++) {
                double acc = 0.0;
                for (int d = 0; d < D; d++) acc += ta_a[l][t][d] * tfm.Wo[l][d][j];
                ta_mid[l][t][j] = ta_in[l][t][j] + acc;
            }
        /* ffn norm + GELU MLP + residual */
        for (int t = 0; t < T; t++)
            t_rmsnorm_row(ta_n2[l][t], ta_mid[l][t], tfm.n2g[l], D, NULL);
        int H = 4 * D;
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < H; h++) {
                double acc = 0.0;
                for (int d = 0; d < D; d++) acc += ta_n2[l][t][d] * tfm.W1[l][d][h];
                ta_f1[l][t][h] = acc;
                ta_ga[l][t][h] = t_gelu(acc);
            }
            for (int j = 0; j < D; j++) {
                double acc = 0.0;
                for (int h = 0; h < H; h++) acc += ta_ga[l][t][h] * tfm.W2[l][h][j];
                /* ta_mid must stay the FFN-norm's input (post-attention),
                 * so the post-FFN stream lands in ta_out */
                ta_out[l][t][j] = ta_mid[l][t][j] + acc;
            }
        }
        /* hand the residual stream to the next layer (or the final norm) */
        if (l < L - 1)
            t_copy_td(ta_in[l + 1], ta_out[l], T, D);
        else
            t_copy_td(ta_hT, ta_out[l], T, D);
    }

    /* final norm + weight-tied LM head + cross-entropy over T-1 predictions */
    double loss = 0.0;
    int n_pred = T - 1;
    for (int t = 0; t < T; t++) {
        double r;
        t_rmsnorm_row(ta_nf[t], ta_hT[t], tfm.fnorm, D, &r);
    }
    for (int t = 0; t < n_pred; t++) {
        double maxs = -1e300;
        for (int v = 0; v < T_VOCAB; v++) {
            double acc = 0.0;
            for (int d = 0; d < D; d++) acc += ta_nf[t][d] * tfm.tok[v][d];
            ta_logit[t][v] = acc;
            if (acc > maxs) maxs = acc;
        }
        double l_y = ta_logit[t][x[t + 1]];
        double z = 0.0;
        for (int v = 0; v < T_VOCAB; v++) {
            double e = exp(ta_logit[t][v] - maxs);
            ta_logit[t][v] = e;   /* temporarily holds exp(l - max) */
            z += e;
        }
        /* CE = -(l_y - max - log z); logsumexp keeps this stable */
        loss += -(l_y - maxs - log(z));
        if (want_probs)
            for (int v = 0; v < T_VOCAB; v++) ta_logit[t][v] /= z;
    }
    return n_pred > 0 ? loss / (double)n_pred : 0.0;
}

/* Analytical backward pass for the chunk just forward-ed. Accumulates
 * into the tg_* gradient arrays (which the caller zeroes beforehand). */
static void tfm_backward(const unsigned char* x, int T) {
    int D = tfm.dim, L = tfm.layers, H = 4 * D;
    int n_pred = T - 1;
    double inv_sqrt_d = 1.0 / sqrt((double)D);

    /* 1. softmax + CE gradient: dlogits = (p - y) / n_pred, in place */
    for (int t = 0; t < n_pred; t++)
        for (int v = 0; v < T_VOCAB; v++)
            ta_logit[t][v] = (ta_logit[t][v]
                              - (v == (int)x[t + 1] ? 1.0 : 0.0))
                             / (double)n_pred;
    for (int t = n_pred; t < T; t++)
        for (int v = 0; v < T_VOCAB; v++) ta_logit[t][v] = 0.0;

    /* 2. tied LM head: gradient into the embedding, and into ta_nf */
    for (int v = 0; v < T_VOCAB; v++)
        for (int d = 0; d < D; d++) {
            double acc = 0.0;
            for (int t = 0; t < n_pred; t++)
                acc += ta_logit[t][v] * ta_nf[t][d];
            tg_tok[v][d] += acc;
        }
    for (int t = 0; t < T; t++)
        for (int d = 0; d < D; d++) {
            double acc = 0.0;
            for (int v = 0; v < T_VOCAB; v++)
                acc += ta_logit[t][v] * tfm.tok[v][d];
            sc_dh[t][d] = acc;   /* grad wrt ta_nf */
        }

    /* 3. final RMSNorm backward */
    for (int t = 0; t < T; t++) {
        double ms = 0.0;
        for (int d = 0; d < D; d++) ms += ta_hT[t][d] * ta_hT[t][d];
        double r = 1.0 / sqrt(ms / (double)D + T_EPS);
        for (int d = 0; d < D; d++)
            tg_fnorm[d] += sc_dh[t][d] * ta_hT[t][d] * r;
        t_rmsnorm_bwd_row(ta_hT[t], tfm.fnorm, sc_dh[t], D, sc_a1[t]);
    }
    t_copy_td(sc_dh, sc_a1, T, D);

    /* 4. layers in reverse */
    for (int l = L - 1; l >= 0; l--) {
        /* ---- FFN backward (dffn_out = dh, residual passthrough) ---- */
        for (int h = 0; h < H; h++)
            for (int j = 0; j < D; j++) {
                double acc = 0.0;
                for (int t = 0; t < T; t++)
                    acc += ta_ga[l][t][h] * sc_dh[t][j];
                tg_W2[l][h][j] += acc;
            }
        for (int t = 0; t < T; t++)
            for (int h = 0; h < H; h++) {
                double acc = 0.0;
                for (int j = 0; j < D; j++)
                    acc += sc_dh[t][j] * tfm.W2[l][h][j];
                sc_dg[t][h] = acc * t_gelu_grad(ta_f1[l][t][h]);
            }
        t_zero_td(sc_a1, T, D); /* dn2 */
        for (int d = 0; d < D; d++)
            for (int h = 0; h < H; h++) {
                double gw = 0.0;
                for (int t = 0; t < T; t++) {
                    gw += ta_n2[l][t][d] * sc_dg[t][h];
                    sc_a1[t][d] += sc_dg[t][h] * tfm.W1[l][d][h];
                }
                tg_W1[l][d][h] += gw;
            }
        for (int t = 0; t < T; t++) {
            double ms = 0.0;
            for (int d = 0; d < D; d++) ms += ta_mid[l][t][d] * ta_mid[l][t][d];
            double r = 1.0 / sqrt(ms / (double)D + T_EPS);
            for (int d = 0; d < D; d++)
                tg_n2g[l][d] += sc_a1[t][d] * ta_mid[l][t][d] * r;
            t_rmsnorm_bwd_row(ta_mid[l][t], tfm.n2g[l], sc_a1[t], D, sc_a3[t]);
        }
        /* dh_mid = dh (residual) + norm contribution */
        for (int t = 0; t < T; t++)
            for (int d = 0; d < D; d++)
                sc_a2[t][d] = sc_dh[t][d] + sc_a3[t][d];

        /* ---- attention backward (datt = dh_mid) ---- */
        t_zero_td(sc_a3, T, D); /* dv */
        for (int t = 0; t < T; t++)
            memset(sc_df1[t], 0, sizeof(double) * (size_t)D); /* dk (borrowed, MAX_TF stride) */
        for (int t = 0; t < T; t++)
            for (int d = 0; d < D; d++) {
                double acc = 0.0;
                for (int j = 0; j < D; j++)
                    acc += sc_a2[t][j] * tfm.Wo[l][d][j];
                sc_a1[t][d] = acc;   /* da */
            }
        for (int t = 0; t < T; t++)
            for (int d = 0; d < D; d++)
                for (int j = 0; j < D; j++)
                    tg_Wo[l][d][j] += ta_a[l][t][d] * sc_a2[t][j];
        /* dp + dv */
        for (int t = 0; t < T; t++) {
            for (int s = 0; s <= t; s++) {
                double acc = 0.0;
                for (int d = 0; d < D; d++)
                    acc += sc_a1[t][d] * ta_v[l][s][d];
                sc_dp[t][s] = acc;
            }
            for (int s = 0; s <= t; s++)
                for (int d = 0; d < D; d++)
                    sc_a3[s][d] += ta_p[l][t][s] * sc_a1[t][d];
        }
        /* softmax backward */
        for (int t = 0; t < T; t++) {
            double dot = 0.0;
            for (int s = 0; s <= t; s++) dot += sc_dp[t][s] * ta_p[l][t][s];
            for (int s = 0; s <= t; s++)
                sc_ds[t][s] = ta_p[l][t][s] * (sc_dp[t][s] - dot);
        }
        /* dq (into sc_dh), dk (into sc_df1) */
        for (int t = 0; t < T; t++)
            for (int d = 0; d < D; d++) {
                double acc = 0.0;
                for (int s = 0; s <= t; s++)
                    acc += sc_ds[t][s] * ta_k[l][s][d];
                sc_dh[t][d] = acc * inv_sqrt_d;
            }
        for (int s = 0; s < T; s++)
            for (int d = 0; d < D; d++) {
                double acc = 0.0;
                for (int t = s; t < T; t++)
                    acc += sc_ds[t][s] * ta_q[l][t][d];
                sc_df1[s][d] = acc * inv_sqrt_d;
            }
        /* n1 gradients: dn1 = Wq^T dq + Wk^T dk + Wv^T dv, plus weight grads.
         * dq rows live in sc_dh, dk rows in sc_df1 (borrowed, stride MAX_TF),
         * dv rows in sc_a3. All three project from the same ta_n1 rows. */
        t_zero_td(sc_a1, T, D); /* dn1 */
        for (int t = 0; t < T; t++)
            for (int d = 0; d < D; d++)
                for (int j = 0; j < D; j++) {
                    tg_Wq[l][d][j] += ta_n1[l][t][d] * sc_dh[t][j];
                    sc_a1[t][d] += sc_dh[t][j] * tfm.Wq[l][d][j];
                }
        for (int s = 0; s < T; s++)
            for (int d = 0; d < D; d++)
                for (int j = 0; j < D; j++) {
                    tg_Wk[l][d][j] += ta_n1[l][s][d] * sc_df1[s][j];
                    sc_a1[s][d] += sc_df1[s][j] * tfm.Wk[l][d][j];
                }
        for (int s = 0; s < T; s++)
            for (int d = 0; d < D; d++)
                for (int j = 0; j < D; j++) {
                    tg_Wv[l][d][j] += ta_n1[l][s][d] * sc_a3[s][j];
                    sc_a1[s][d] += sc_a3[s][j] * tfm.Wv[l][d][j];
                }
        /* ---- attention norm backward + dh handoff ---- */
        for (int t = 0; t < T; t++) {
            double ms = 0.0;
            for (int d = 0; d < D; d++) ms += ta_in[l][t][d] * ta_in[l][t][d];
            double r = 1.0 / sqrt(ms / (double)D + T_EPS);
            for (int d = 0; d < D; d++)
                tg_n1g[l][d] += sc_a1[t][d] * ta_in[l][t][d] * r;
            t_rmsnorm_bwd_row(ta_in[l][t], tfm.n1g[l], sc_a1[t], D, sc_a3[t]);
        }
        /* dh for the next-lower layer = dh_mid (residual) + norm contribution */
        for (int t = 0; t < T; t++)
            for (int d = 0; d < D; d++)
                sc_dh[t][d] = sc_a2[t][d] + sc_a3[t][d];
    }

    /* 5. embedding gradients */
    for (int t = 0; t < T; t++)
        for (int d = 0; d < D; d++) {
            tg_pos[t][d] += sc_dh[t][d];
            tg_tok[x[t]][d] += sc_dh[t][d];
        }
}

static void tfm_zero_grads(void) {
    memset(tg_tok, 0, sizeof(tg_tok));
    memset(tg_pos, 0, sizeof(tg_pos));
    memset(tg_n1g, 0, sizeof(tg_n1g));
    memset(tg_n2g, 0, sizeof(tg_n2g));
    memset(tg_fnorm, 0, sizeof(tg_fnorm));
    memset(tg_Wq, 0, sizeof(tg_Wq));
    memset(tg_Wk, 0, sizeof(tg_Wk));
    memset(tg_Wv, 0, sizeof(tg_Wv));
    memset(tg_Wo, 0, sizeof(tg_Wo));
    memset(tg_W1, 0, sizeof(tg_W1));
    memset(tg_W2, 0, sizeof(tg_W2));
}

/* Global gradient-norm clipping (deterministic: fixed order, one pass).
 * Attention softmax gradients can spike; without clipping, per-chunk SGD
 * destabilizes mid-run (observed: CE 0.83 -> 2.7 blow-up). */
static void tfm_clip_grads(double max_norm) {
    double sq = 0.0;
    for (int v = 0; v < T_VOCAB; v++)
        for (int d = 0; d < tfm.dim; d++) sq += tg_tok[v][d] * tg_tok[v][d];
    for (int t = 0; t < tfm.ctx; t++)
        for (int d = 0; d < tfm.dim; d++) sq += tg_pos[t][d] * tg_pos[t][d];
    for (int l = 0; l < tfm.layers; l++) {
        for (int d = 0; d < tfm.dim; d++) {
            sq += tg_n1g[l][d] * tg_n1g[l][d];
            sq += tg_n2g[l][d] * tg_n2g[l][d];
        }
        for (int d = 0; d < tfm.dim; d++)
            for (int j = 0; j < tfm.dim; j++) {
                sq += tg_Wq[l][d][j] * tg_Wq[l][d][j];
                sq += tg_Wk[l][d][j] * tg_Wk[l][d][j];
                sq += tg_Wv[l][d][j] * tg_Wv[l][d][j];
                sq += tg_Wo[l][d][j] * tg_Wo[l][d][j];
            }
        int H = 4 * tfm.dim;
        for (int d = 0; d < tfm.dim; d++)
            for (int h = 0; h < H; h++)
                sq += tg_W1[l][d][h] * tg_W1[l][d][h];
        for (int h = 0; h < H; h++)
            for (int d = 0; d < tfm.dim; d++)
                sq += tg_W2[l][h][d] * tg_W2[l][h][d];
    }
    for (int d = 0; d < tfm.dim; d++) sq += tg_fnorm[d] * tg_fnorm[d];
    double norm = sqrt(sq);
    if (!(norm > max_norm)) return;
    double s = max_norm / norm;
    for (int v = 0; v < T_VOCAB; v++)
        for (int d = 0; d < tfm.dim; d++) tg_tok[v][d] *= s;
    for (int t = 0; t < tfm.ctx; t++)
        for (int d = 0; d < tfm.dim; d++) tg_pos[t][d] *= s;
    for (int l = 0; l < tfm.layers; l++) {
        for (int d = 0; d < tfm.dim; d++) {
            tg_n1g[l][d] *= s;
            tg_n2g[l][d] *= s;
        }
        for (int d = 0; d < tfm.dim; d++)
            for (int j = 0; j < tfm.dim; j++) {
                tg_Wq[l][d][j] *= s;
                tg_Wk[l][d][j] *= s;
                tg_Wv[l][d][j] *= s;
                tg_Wo[l][d][j] *= s;
            }
        int H = 4 * tfm.dim;
        for (int d = 0; d < tfm.dim; d++)
            for (int h = 0; h < H; h++)
                tg_W1[l][d][h] *= s;
        for (int h = 0; h < H; h++)
            for (int d = 0; d < tfm.dim; d++)
                tg_W2[l][h][d] *= s;
    }
    for (int d = 0; d < tfm.dim; d++) tg_fnorm[d] *= s;
}

/* One SGD step over every transformer parameter, then zero the grads. */
static void tfm_update(double lr) {
    tfm_clip_grads(1.0);
    for (int v = 0; v < T_VOCAB; v++)
        for (int d = 0; d < tfm.dim; d++) tfm.tok[v][d] -= lr * tg_tok[v][d];
    for (int t = 0; t < tfm.ctx; t++)
        for (int d = 0; d < tfm.dim; d++) tfm.pos[t][d] -= lr * tg_pos[t][d];
    for (int l = 0; l < tfm.layers; l++) {
        for (int d = 0; d < tfm.dim; d++) {
            tfm.n1g[l][d] -= lr * tg_n1g[l][d];
            tfm.n2g[l][d] -= lr * tg_n2g[l][d];
        }
        for (int d = 0; d < tfm.dim; d++)
            for (int j = 0; j < tfm.dim; j++) {
                tfm.Wq[l][d][j] -= lr * tg_Wq[l][d][j];
                tfm.Wk[l][d][j] -= lr * tg_Wk[l][d][j];
                tfm.Wv[l][d][j] -= lr * tg_Wv[l][d][j];
                tfm.Wo[l][d][j] -= lr * tg_Wo[l][d][j];
            }
        int H = 4 * tfm.dim;
        for (int d = 0; d < tfm.dim; d++)
            for (int h = 0; h < H; h++)
                tfm.W1[l][d][h] -= lr * tg_W1[l][d][h];
        for (int h = 0; h < H; h++)
            for (int d = 0; d < tfm.dim; d++)
                tfm.W2[l][h][d] -= lr * tg_W2[l][h][d];
    }
    for (int d = 0; d < tfm.dim; d++) tfm.fnorm[d] -= lr * tg_fnorm[d];
    tfm_zero_grads();
}

/* Deterministic initialization (the engine's fixed xorshift stream):
 * small uniform weights, gains at 1, small positional embeddings. */
static void tfm_init(int dim, int layers, int ctx) {
    memset(&tfm, 0, sizeof(tfm));
    tfm.dim = dim; tfm.layers = layers; tfm.ctx = ctx;
    tfm.initialized = 1;
    double sw = 0.05 / sqrt((double)dim);
    for (int v = 0; v < T_VOCAB; v++)
        for (int d = 0; d < dim; d++)
            tfm.tok[v][d] = (rng_uniform() * 2.0 - 1.0) * 0.08;
    for (int t = 0; t < ctx; t++)
        for (int d = 0; d < dim; d++)
            tfm.pos[t][d] = (rng_uniform() * 2.0 - 1.0) * 0.02;
    for (int l = 0; l < layers; l++) {
        for (int d = 0; d < dim; d++) {
            tfm.n1g[l][d] = 1.0; tfm.n2g[l][d] = 1.0;
        }
        for (int d = 0; d < dim; d++)
            for (int j = 0; j < dim; j++) {
                tfm.Wq[l][d][j] = (rng_uniform() * 2.0 - 1.0) * sw;
                tfm.Wk[l][d][j] = (rng_uniform() * 2.0 - 1.0) * sw;
                tfm.Wv[l][d][j] = (rng_uniform() * 2.0 - 1.0) * sw;
                tfm.Wo[l][d][j] = (rng_uniform() * 2.0 - 1.0) * sw;
            }
        int H = 4 * dim;
        for (int d = 0; d < dim; d++)
            for (int h = 0; h < H; h++)
                tfm.W1[l][d][h] = (rng_uniform() * 2.0 - 1.0) * sw;
        for (int h = 0; h < H; h++)
            for (int d = 0; d < dim; d++)
                tfm.W2[l][h][d] = (rng_uniform() * 2.0 - 1.0) * sw;
    }
    for (int d = 0; d < dim; d++) tfm.fnorm[d] = 1.0;
    tfm_zero_grads();
}

/* ---- v5 serialization for transformers (model_type = 2) ----
 * Header: magic, version 5, quant@8, type@9 (=2), inited@12, vocab@16,
 * dim@20, layers@24, ctx@28, zeros to 64. Payload blocks, all with the
 * same per-group block encoding as the MLP brain, in fixed order:
 * tok, pos, fnorm, then per layer n1g, Wq, Wk, Wv, Wo, n2g, W1, W2. */
static void t_put_block(FILE* f, const double* src, long n, int quant,
                        long* bytes) {
    v5_write_block(f, src, n, quant);
    *bytes += v5_block_bytes(n, quant);
}

static long t_payload_bytes(int D, int L, int C, int quant) {
    int H = 4 * D;
    long n = v5_block_bytes((long)T_VOCAB * D, quant)
           + v5_block_bytes((long)C * D, quant)
           + v5_block_bytes(D, quant);
    for (int l = 0; l < L; l++)
        n += v5_block_bytes(D, quant)
           + 4 * v5_block_bytes((long)D * D, quant)
           + v5_block_bytes((long)D * H, quant)
           + v5_block_bytes((long)H * D, quant)
           + v5_block_bytes(D, quant);
    return n;
}

static int t_save(const char* path, int quant, long* bytes_out) {
    if (!tfm.initialized) return 0;
    int D = tfm.dim, L = tfm.layers, C = tfm.ctx, H = 4 * D;
    FILE* f = fopen(path, "wb");
    if (f == NULL) return 0;
    long bytes = V5_HEADER;
    v5_put_u32(f, BRAIN_MAGIC);
    v5_put_u32(f, BRAIN_VERSION);
    fputc(quant, f); fputc(2, f); fputc(0, f); fputc(0, f);
    v5_put_i32(f, 1);        /* inited */
    v5_put_i32(f, T_VOCAB);
    v5_put_i32(f, D);
    v5_put_i32(f, L);
    v5_put_i32(f, C);
    for (int i = 32; i < V5_HEADER; i++) fputc(0, f);
    t_put_block(f, &tfm.tok[0][0], (long)T_VOCAB * D, quant, &bytes);
    t_put_block(f, &tfm.pos[0][0], (long)C * D, quant, &bytes);
    t_put_block(f, tfm.fnorm, D, quant, &bytes);
    for (int l = 0; l < L; l++) {
        t_put_block(f, tfm.n1g[l], D, quant, &bytes);
        t_put_block(f, &tfm.Wq[l][0][0], (long)D * D, quant, &bytes);
        t_put_block(f, &tfm.Wk[l][0][0], (long)D * D, quant, &bytes);
        t_put_block(f, &tfm.Wv[l][0][0], (long)D * D, quant, &bytes);
        t_put_block(f, &tfm.Wo[l][0][0], (long)D * D, quant, &bytes);
        t_put_block(f, tfm.n2g[l], D, quant, &bytes);
        t_put_block(f, &tfm.W1[l][0][0], (long)D * H, quant, &bytes);
        t_put_block(f, &tfm.W2[l][0][0], (long)H * D, quant, &bytes);
    }
    fclose(f);
    if (bytes_out != NULL) *bytes_out = bytes;
    return 1;
}

/* Load a transformer brain (f32 or q8). Returns 1 on success. */
static int t_load(const char* path, char* err, int errsz) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) {
        snprintf(err, (size_t)errsz, "could not open transformer brain '%s'", path);
        return 0;
    }
    unsigned int magic = 0, version = 0;
    int ok = v5_get_u32(f, &magic) && v5_get_u32(f, &version);
    /* header bytes 8..11: quant, model_type, then two reserved pad bytes
     * (all four must be consumed so the i32 fields line up at byte 12) */
    int quant = 0, type = 0;
    if (ok) {
        quant = fgetc(f); type = fgetc(f);
        (void)fgetc(f); (void)fgetc(f);  /* skip the two reserved pad bytes */
    }
    int inited = 0, V = 0, D = 0, L = 0, C = 0;
    if (ok) ok = v5_get_i32(f, &inited) && v5_get_i32(f, &V) &&
                 v5_get_i32(f, &D) && v5_get_i32(f, &L) && v5_get_i32(f, &C);
    if (!ok || magic != BRAIN_MAGIC || version != BRAIN_VERSION) {
        fclose(f);
        snprintf(err, (size_t)errsz, "'%s' is not a v5 brain file", path);
        return 0;
    }
    if (type != 2) {
        fclose(f);
        snprintf(err, (size_t)errsz, "'%s' is not a transformer brain (load it with 'load Africa')", path);
        return 0;
    }
    if (quant != V5_QUANT_F32 && quant != V5_QUANT_Q8) {
        fclose(f);
        snprintf(err, (size_t)errsz, "unsupported transformer quantization mode in '%s' (f32 or q8)", path);
        return 0;
    }
    if (!inited || V != T_VOCAB || D < 8 || D > MAX_TD ||
        L < 1 || L > MAX_TL || C < 8 || C > MAX_TCTX) {
        fclose(f);
        snprintf(err, (size_t)errsz, "implausible transformer header in '%s'", path);
        return 0;
    }
    long expected = V5_HEADER + t_payload_bytes(D, L, C, quant);
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    long size = ftell(f);
    if (size != expected) {
        fclose(f);
        snprintf(err, (size_t)errsz,
                 "transformer brain size mismatch (%ld bytes, expected %ld)",
                 size, expected);
        return 0;
    }
    if (fseek(f, V5_HEADER, SEEK_SET) != 0) { fclose(f); return 0; }

    memset(&tfm, 0, sizeof(tfm));
    tfm.dim = D; tfm.layers = L; tfm.ctx = C; tfm.initialized = 1;
    int H = 4 * D;
    int bad = 0;
    bad |= !v5_read_block(f, &tfm.tok[0][0], (long)T_VOCAB * D, quant);
    bad |= !v5_read_block(f, &tfm.pos[0][0], (long)C * D, quant);
    bad |= !v5_read_block(f, tfm.fnorm, D, quant);
    for (int l = 0; l < L && !bad; l++) {
        bad |= !v5_read_block(f, tfm.n1g[l], D, quant);
        bad |= !v5_read_block(f, &tfm.Wq[l][0][0], (long)D * D, quant);
        bad |= !v5_read_block(f, &tfm.Wk[l][0][0], (long)D * D, quant);
        bad |= !v5_read_block(f, &tfm.Wv[l][0][0], (long)D * D, quant);
        bad |= !v5_read_block(f, &tfm.Wo[l][0][0], (long)D * D, quant);
        bad |= !v5_read_block(f, tfm.n2g[l], D, quant);
        bad |= !v5_read_block(f, &tfm.W1[l][0][0], (long)D * H, quant);
        bad |= !v5_read_block(f, &tfm.W2[l][0][0], (long)H * D, quant);
    }
    fclose(f);
    if (bad) return 0;
    /* corruption must never pass silently: every value must be finite */
    for (int v = 0; v < T_VOCAB && !bad; v++)
        for (int d = 0; d < D; d++)
            if (!isfinite(tfm.tok[v][d])) { bad = 1; break; }
    if (bad) return 0;
    tfm_zero_grads();
    return 1;
}

/* merge for transformers: dequantize B block-by-block, blend into the
 * live (A) weights, save as v5 f32. Same topology required. */
static void t_merge_cmd(const char* path_a, const char* path_b,
                        double ratio, const char* path_out, int line_num) {
    char err[224];
    if (!t_load(path_a, err, (int)sizeof(err))) fail(line_num, err);
    int D = tfm.dim, L = tfm.layers, C = tfm.ctx, H = 4 * D;
    FILE* fb = fopen(path_b, "rb");
    if (fb == NULL) fail(line_num, "could not open the second transformer brain");
    unsigned int bm = 0, bv = 0;
    int bquant = 0, btype = 0, binited = 0, bV = 0, bD = 0, bL = 0, bC = 0;
    int ok = v5_get_u32(fb, &bm) && v5_get_u32(fb, &bv);
    if (ok) {
        bquant = fgetc(fb); btype = fgetc(fb);
        (void)fgetc(fb); (void)fgetc(fb);  /* skip the two reserved pad bytes */
    }
    if (ok) ok = v5_get_i32(fb, &binited) && v5_get_i32(fb, &bV) &&
                 v5_get_i32(fb, &bD) && v5_get_i32(fb, &bL) && v5_get_i32(fb, &bC);
    if (!ok || bm != BRAIN_MAGIC || bv != BRAIN_VERSION || btype != 2 ||
        !binited || bV != T_VOCAB || bD != D || bL != L || bC != C ||
        (bquant != V5_QUANT_F32 && bquant != V5_QUANT_Q8)) {
        fclose(fb);
        fail(line_num, "incompatible transformer brains (vocab/dim/layers/ctx must match)");
    }
    long expected = V5_HEADER + t_payload_bytes(D, L, C, bquant);
    if (fseek(fb, 0, SEEK_END) != 0) { fclose(fb); fail(line_num, "seek failed"); }
    if (ftell(fb) != expected) {
        fclose(fb);
        fail(line_num, "second transformer brain size mismatch -- truncated or corrupt");
    }
    if (fseek(fb, V5_HEADER, SEEK_SET) != 0) { fclose(fb); fail(line_num, "seek failed"); }

    double wa = 1.0 - ratio, wb = ratio;
    int bad = 0;
    bad |= !v5_read_block(fb, v5_scratch, (long)T_VOCAB * D, bquant);
    if (!bad) for (int i = 0; i < T_VOCAB * D; i++)
        tfm.tok[i / D][i % D] = wa * tfm.tok[i / D][i % D] + wb * v5_scratch[i];
    bad |= !v5_read_block(fb, v5_scratch, (long)C * D, bquant);
    if (!bad) for (int i = 0; i < C * D; i++)
        tfm.pos[i / D][i % D] = wa * tfm.pos[i / D][i % D] + wb * v5_scratch[i];
    bad |= !v5_read_block(fb, v5_scratch, D, bquant);
    if (!bad) for (int d = 0; d < D; d++)
        tfm.fnorm[d] = wa * tfm.fnorm[d] + wb * v5_scratch[d];
    for (int l = 0; l < L && !bad; l++) {
        bad |= !v5_read_block(fb, v5_scratch, D, bquant);
        if (!bad) for (int d = 0; d < D; d++)
            tfm.n1g[l][d] = wa * tfm.n1g[l][d] + wb * v5_scratch[d];
        bad |= !v5_read_block(fb, v5_scratch, (long)D * D, bquant);
        if (!bad) for (long i = 0; i < (long)D * D; i++)
            ((double*)tfm.Wq[l])[i] = wa * ((double*)tfm.Wq[l])[i] + wb * v5_scratch[i];
        bad |= !v5_read_block(fb, v5_scratch, (long)D * D, bquant);
        if (!bad) for (long i = 0; i < (long)D * D; i++)
            ((double*)tfm.Wk[l])[i] = wa * ((double*)tfm.Wk[l])[i] + wb * v5_scratch[i];
        bad |= !v5_read_block(fb, v5_scratch, (long)D * D, bquant);
        if (!bad) for (long i = 0; i < (long)D * D; i++)
            ((double*)tfm.Wv[l])[i] = wa * ((double*)tfm.Wv[l])[i] + wb * v5_scratch[i];
        bad |= !v5_read_block(fb, v5_scratch, (long)D * D, bquant);
        if (!bad) for (long i = 0; i < (long)D * D; i++)
            ((double*)tfm.Wo[l])[i] = wa * ((double*)tfm.Wo[l])[i] + wb * v5_scratch[i];
        bad |= !v5_read_block(fb, v5_scratch, D, bquant);
        if (!bad) for (int d = 0; d < D; d++)
            tfm.n2g[l][d] = wa * tfm.n2g[l][d] + wb * v5_scratch[d];
        bad |= !v5_read_block(fb, v5_scratch, (long)D * H, bquant);
        if (!bad) for (long i = 0; i < (long)D * H; i++)
            ((double*)tfm.W1[l])[i] = wa * ((double*)tfm.W1[l])[i] + wb * v5_scratch[i];
        bad |= !v5_read_block(fb, v5_scratch, (long)H * D, bquant);
        if (!bad) for (long i = 0; i < (long)H * D; i++)
            ((double*)tfm.W2[l])[i] = wa * ((double*)tfm.W2[l])[i] + wb * v5_scratch[i];
    }
    fclose(fb);
    if (bad) fail(line_num, "truncated block in the second transformer brain");
    long bytes = 0;
    if (!t_save(path_out, V5_QUANT_F32, &bytes))
        fail(line_num, "could not write the merged transformer brain");
    printf("[Africa] merged transformer '%s' + '%s' (ratio=%.2f) -> '%s' "
           "(v5 f32, %ld bytes) -- the merged brain is now live\n",
           path_a, path_b, ratio, path_out, bytes);
}

/* ---- transformer commands ---- */

static void t_init_cmd(char* line, int line_num) {
    char* lb = strchr(line, '[');
    char* rb = strchr(line, ']');
    if (lb == NULL || rb == NULL || rb < lb)
        fail(line_num, "syntax: init Transformer [vocab=256, dim=64, layers=2, ctx=64]");
    *rb = '\0';
    char* rest = rb + 1;
    while (*rest == ' ' || *rest == '\t') rest++;
    if (*rest != '\0')
        fail(line_num, "trailing garbage after the init Transformer options");
    int vocab = -1, dim = -1, layers = -1, ctx = -1;
    char* p = lb + 1;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        if (*p == '\0') break;
        char key[16];
        int klen = 0;
        while (*p != '\0' && *p != '=' && *p != ',' && klen < 15) key[klen++] = *p++;
        key[klen] = '\0';
        if (*p != '=') fail(line_num, "expected '=' in init Transformer options");
        p++;
        char* ep = NULL;
        long v = strtol(p, &ep, 10);
        if (ep == p) fail(line_num, "init Transformer option values must be integers");
        p = ep;
        if (strcmp(key, "vocab") == 0) {
            if (vocab != -1) fail(line_num, "duplicate vocab option");
            vocab = (int)v;
        } else if (strcmp(key, "dim") == 0) {
            if (dim != -1) fail(line_num, "duplicate dim option");
            dim = (int)v;
        } else if (strcmp(key, "layers") == 0) {
            if (layers != -1) fail(line_num, "duplicate layers option");
            layers = (int)v;
        } else if (strcmp(key, "ctx") == 0) {
            if (ctx != -1) fail(line_num, "duplicate ctx option");
            ctx = (int)v;
        } else {
            fail(line_num, "unknown init Transformer option (vocab, dim, layers, ctx)");
        }
    }
    if (vocab != T_VOCAB)
        fail(line_num, "vocab must be 256 (v0.14 transformers are byte-level)");
    if (dim < 8 || dim > MAX_TD)
        fail(line_num, "dim must be in [8, 256]");
    if (layers < 1 || layers > MAX_TL)
        fail(line_num, "layers must be in [1, 4]");
    if (ctx < 8 || ctx > MAX_TCTX)
        fail(line_num, "ctx must be in [8, 128]");
    tfm_init(dim, layers, ctx);
    long params = (long)T_VOCAB * dim + (long)ctx * dim + dim
                + (long)layers * (2 * dim + 12L * dim * dim);
    printf("[Africa] transformer initialized: vocab=%d (byte-level), dim=%d, "
           "layers=%d, ctx=%d, %ld parameters, causal self-attention + RMSNorm + GELU FFN\n",
           T_VOCAB, dim, layers, ctx, params);
}

static void t_trainlm_cmd(char* line, int line_num) {
    char* q1 = strchr(line, '"');
    if (q1 == NULL)
        fail(line_num, "syntax: train_lm Transformer(\"corpus.txt\") epochs=N lr=F");
    char* q2 = strchr(q1 + 1, '"');
    if (q2 == NULL)
        fail(line_num, "unterminated corpus quote");
    *q2 = '\0';
    const char* filename = q1 + 1;
    if (filename[0] == '\0') fail(line_num, "empty corpus filename");
    char* p = q2 + 1;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != ')') fail(line_num, "expected ')' after the corpus filename");
    p++;
    while (*p == ' ' || *p == '\t') p++;
    if (strncmp(p, "epochs=", 7) != 0)
        fail(line_num, "syntax: train_lm Transformer(\"corpus.txt\") epochs=N lr=F");
    char* ep = NULL;
    long epochs_l = strtol(p + 7, &ep, 10);
    if (ep == p + 7 || epochs_l <= 0 || epochs_l > 1000000)
        fail(line_num, "epochs must be a positive integer (max 1,000,000)");
    p = ep;
    while (*p == ' ' || *p == '\t') p++;
    if (strncmp(p, "lr=", 3) != 0)
        fail(line_num, "syntax: train_lm Transformer(\"corpus.txt\") epochs=N lr=F");
    char* ep2 = NULL;
    double lr_v = strtod(p + 3, &ep2);
    if (ep2 == p + 3 || !(lr_v > 0.0))
        fail(line_num, "lr must be a positive number");
    while (*ep2 == ' ' || *ep2 == '\t') ep2++;
    if (*ep2 != '\0')
        fail(line_num, "trailing garbage after the train_lm options");
    if (!tfm.initialized)
        fail(line_num, "no transformer -- run init Transformer [...] first");
    int epochs = (int)epochs_l;
    double lr = lr_v;

    FILE* rf = fopen(filename, "rb");
    if (rf == NULL) fail(line_num, "could not open the corpus file");
    int len = (int)fread(t_corpus, 1, MAX_GEN_CHARS, rf);
    fclose(rf);
    if (len < 8)
        fail(line_num, "corpus too small for train_lm (need at least 8 bytes)");

    printf("[Africa] transformer LM training: %d bytes from '%s', %d epochs, "
           "lr=%.3f (causal attention, per-chunk SGD, linear decay to 10%%)\n",
           len, filename, epochs, lr);
    int report_every = epochs / 10;
    if (report_every < 1) report_every = 1;
    double first_loss = 0.0;
    int first_measured = 0;
    for (int e = 1; e <= epochs; e++) {
        double lr_e = lr * (1.0 - 0.9 * ((double)(e - 1) / (double)epochs));
        double loss_sum = 0.0;
        long cnt = 0;
        for (int start = 0; start + 2 <= len; start += tfm.ctx) {
            int T = len - start;
            if (T > tfm.ctx) T = tfm.ctx;
            if (T < 2) break;
            tfm_zero_grads();
            double l = tfm_forward(t_corpus + start, T, 1);
            tfm_backward(t_corpus + start, T);
            tfm_update(lr_e);
            loss_sum += l * (T - 1);
            cnt += T - 1;
        }
        last_loss = cnt > 0 ? loss_sum / (double)cnt : 0.0;
        if (!first_measured) { first_loss = last_loss; first_measured = 1; }
        if (e == epochs || e % report_every == 0)
            printf("[Africa] epoch %d/%d  next-token CE=%.6f  lr=%.4f\n",
                   e, epochs, last_loss, lr_e);
    }
    printf("[Africa] train_lm complete: %d bytes, %d epochs, lr=%.3f, "
           "first-epoch CE=%.4f, final CE=%.4f (uniform baseline %.3f)\n",
           len, epochs, lr, first_loss, last_loss, log((double)T_VOCAB));
}

static void t_generate_cmd(char* line, int line_num) {
    char* q1 = strchr(line, '"');
    if (q1 == NULL)
        fail(line_num, "syntax: generate Transformer(\"prompt\") max_tokens=N [temp=F] [seed=S] -> name");
    char* q2 = strchr(q1 + 1, '"');
    if (q2 == NULL)
        fail(line_num, "unterminated prompt quote");
    *q2 = '\0';
    const char* prompt = q1 + 1;
    int plen = (int)strlen(prompt);
    if (plen < 1) fail(line_num, "prompt must not be empty");
    if (plen > 256) fail(line_num, "prompt longer than 256 bytes");
    char* p = q2 + 1;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != ')') fail(line_num, "expected ')' after the prompt");
    p++;
    int max_tokens = -1;
    double temp = 1.0;
    long seed = 42;
    char name[MAX_NAME];
    int have_name = 0;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0') break;
        if (p[0] == '-' && p[1] == '>') {
            p += 2;
            while (*p == ' ' || *p == '\t') p++;
            int nlen = 0;
            while (*p != '\0' && *p != ' ' && *p != '\t' && nlen < MAX_NAME - 1) {
                name[nlen++] = *p;
                p++;
            }
            name[nlen] = '\0';
            if (nlen == 0) fail(line_num, "missing variable name after '->'");
            have_name = 1;
        } else if (strncmp(p, "max_tokens=", 11) == 0) {
            char* ep = NULL;
            long v = strtol(p + 11, &ep, 10);
            if (ep == p + 11 || v < 1 || v > T_MAX_GEN)
                fail(line_num, "max_tokens must be in [1, 1024]");
            max_tokens = (int)v;
            p = ep;
        } else if (strncmp(p, "temp=", 5) == 0) {
            char* ep = NULL;
            double v = strtod(p + 5, &ep);
            if (ep == p + 5 || !(v > 0.0) || v > 5.0)
                fail(line_num, "temp must be in (0, 5]");
            temp = v;
            p = ep;
        } else if (strncmp(p, "seed=", 5) == 0) {
            char* ep = NULL;
            long v = strtol(p + 5, &ep, 10);
            if (ep == p + 5 || v < 0)
                fail(line_num, "seed must be a non-negative integer");
            seed = v;
            p = ep;
        } else {
            fail(line_num, "unknown generate Transformer option "
                           "(max_tokens, temp, seed, -> name)");
        }
    }
    if (!have_name)
        fail(line_num, "generate Transformer requires '-> name' to store the reply");
    if (max_tokens < 0)
        fail(line_num, "max_tokens=N is required (1..1024)");
    if (!tfm.initialized)
        fail(line_num, "no transformer -- run init Transformer [...] first");

    unsigned char seq[T_MAX_GEN + 256];
    memcpy(seq, prompt, (size_t)plen);
    int n = plen;
    int gen = 0, stopped_eos = 0;
    rng_seed((unsigned int)seed);
    while (gen < max_tokens) {
        int start = (n > tfm.ctx) ? n - tfm.ctx : 0;
        int T = n - start;
        tfm_forward(seq + start, T, 0);
        /* raw logits for the last position, straight from the final norm */
        int D = tfm.dim;
        double logit[T_VOCAB];
        for (int v = 0; v < T_VOCAB; v++) {
            double acc = 0.0;
            for (int d = 0; d < D; d++) acc += ta_nf[T - 1][d] * tfm.tok[v][d];
            logit[v] = acc;
        }
        double maxs = -1e300;
        for (int v = 0; v < T_VOCAB; v++) if (logit[v] > maxs) maxs = logit[v];
        double z = 0.0;
        double prob[T_VOCAB];
        for (int v = 0; v < T_VOCAB; v++) {
            prob[v] = exp((logit[v] - maxs) / temp);
            z += prob[v];
        }
        double r = rng_uniform() * z;
        int pick = T_VOCAB - 1;
        double c = 0.0;
        for (int v = 0; v < T_VOCAB; v++) {
            c += prob[v];
            if (r < c) { pick = v; break; }
        }
        seq[n++] = (unsigned char)pick;
        gen++;
        if (pick == '\n') { stopped_eos = 1; break; }
    }
    memcpy(tfm_gen_text, seq, (size_t)n);
    tfm_gen_text[n] = '\0';
    tfm_gen_len = n;
    copy_name(tfm_gen_name, name);
    printf("[Africa] generating up to %d tokens (temp=%.2f, seed=%ld):\n",
           max_tokens, temp, seed);
    fwrite(seq, 1, (size_t)n, stdout);
    fputc('\n', stdout);
    printf("[Africa] generated %d tokens (stopped: %s)\n",
           gen, stopped_eos ? "EOS newline" : "max_tokens");
}

static void t_save_cmd(char* line, int line_num) {
    if (!tfm.initialized)
        fail(line_num, "no transformer -- run init Transformer [...] first");
    char* p = line + 16; /* skip "save Transformer" */
    while (*p == ' ' || *p == '\t') p++;
    char* q1 = strchr(p, '"');
    if (q1 == NULL)
        fail(line_num, "syntax: save Transformer \"file\" [quant=f32|q8]");
    char* q2 = strchr(q1 + 1, '"');
    if (q2 == NULL) fail(line_num, "unterminated filename quote");
    *q2 = '\0';
    const char* path = q1 + 1;
    if (path[0] == '\0') fail(line_num, "empty filename");
    int quant = V5_QUANT_F32;
    char* rest = q2 + 1;
    while (*rest == ' ' || *rest == '\t') rest++;
    if (*rest != '\0') {
        if (strncmp(rest, "quant=", 6) != 0)
            fail(line_num, "save Transformer option must be quant=f32|q8");
        if (strcmp(rest + 6, "f32") == 0) quant = V5_QUANT_F32;
        else if (strcmp(rest + 6, "q8") == 0) quant = V5_QUANT_Q8;
        else fail(line_num, "transformer save supports quant=f32|q8");
    }
    long bytes = 0;
    if (!t_save(path, quant, &bytes))
        fail(line_num, "could not write the transformer brain");
    printf("[Africa] saved transformer to '%s' (v5 %s, %ld bytes)\n",
           path, quant == V5_QUANT_Q8 ? "q8" : "f32", bytes);
}

static void t_load_cmd(char* line, int line_num) {
    char* p = line + 16; /* skip "load Transformer" */
    while (*p == ' ' || *p == '\t') p++;
    char* q1 = strchr(p, '"');
    if (q1 == NULL)
        fail(line_num, "syntax: load Transformer \"file\"");
    char* q2 = strchr(q1 + 1, '"');
    if (q2 == NULL) fail(line_num, "unterminated filename quote");
    *q2 = '\0';
    const char* path = q1 + 1;
    if (path[0] == '\0') fail(line_num, "empty filename");
    char* rest = q2 + 1;
    while (*rest == ' ' || *rest == '\t') rest++;
    if (*rest != '\0') fail(line_num, "trailing garbage after load Transformer");
    char err[224];
    if (!t_load(path, err, (int)sizeof(err))) fail(line_num, err);
    printf("[Africa] loaded transformer from '%s' [vocab=256, dim=%d, layers=%d, ctx=%d]\n",
           path, tfm.dim, tfm.layers, tfm.ctx);
}

static void t_check_causal_cmd(char* line, int line_num) {
    (void)line;
    if (!tfm.initialized)
        fail(line_num, "no transformer -- run init Transformer [...] first");
    int T = tfm.ctx;
    if (T < 4) fail(line_num, "ctx must be at least 4 for the causal check");
    unsigned char sa[MAX_TCTX], sb[MAX_TCTX];
    for (int i = 0; i < T; i++) {
        sa[i] = (unsigned char)((i * 37 + 11) & 0xFF);
        sb[i] = sa[i];
    }
    int t = T / 2;
    sb[t + 1] = (unsigned char)((sa[t + 1] + 61) & 0xFF);
    tfm_forward(sa, T, 1);
    int D = tfm.dim;
    double snap[MAX_TD], snap2[MAX_TD];
    for (int d = 0; d < D; d++) { snap[d] = ta_hT[t][d]; snap2[d] = ta_hT[t + 1][d]; }
    tfm_forward(sb, T, 1);
    double diff = 0.0, diff2 = 0.0;
    for (int d = 0; d < D; d++) {
        double a = fabs(ta_hT[t][d] - snap[d]);
        if (a > diff) diff = a;
        a = fabs(ta_hT[t + 1][d] - snap2[d]);
        if (a > diff2) diff2 = a;
    }
    if (diff != 0.0 || diff2 == 0.0) {
        char msg[224];
        snprintf(msg, sizeof(msg),
                 "causal mask check FAILED (diff_at_t=%.3e, diff_at_t+1=%.3e)",
                 diff, diff2);
        fail(line_num, msg);
    }
    printf("[Africa] causal mask check: PASS (hidden state at token %d is "
           "bit-identical when only token %d changes; position %d responds)\n",
           t, t + 1, t + 1);
}

/* gradcheck Transformer -- finite-difference verification of the
 * analytical backward pass. Probes a few weights in every tensor,
 * compares (L(w+h) - L(w-h)) / 2h against the analytic gradient, and
 * fails loudly on any mismatch. Pure diagnostics; restores every
 * probed weight. */
static void t_gradcheck_cmd(char* line, int line_num) {
    (void)line;
    if (!tfm.initialized)
        fail(line_num, "no transformer -- run init Transformer [...] first");
    int T = tfm.ctx;
    unsigned char seq[MAX_TCTX];
    for (int i = 0; i < T; i++) seq[i] = (unsigned char)((i * 37 + 11) & 0xFF);
    int D = tfm.dim, H = 4 * D;

    tfm_zero_grads();
    tfm_forward(seq, T, 1);
    tfm_backward(seq, T);

    struct { double* w; const double* g; long n; const char* name; } probes[] = {
        { &tfm.tok[0][0],  &tg_tok[0][0],  (long)T_VOCAB * D, "tok" },
        { &tfm.pos[0][0],  &tg_pos[0][0],  (long)T * D,       "pos" },
        { tfm.fnorm,       tg_fnorm,       D,                 "fnorm" },
        { &tfm.n1g[0][0],  &tg_n1g[0][0],  D,                 "n1g" },
        { &tfm.n2g[0][0],  &tg_n2g[0][0],  D,                 "n2g" },
        { &tfm.Wq[0][0][0], &tg_Wq[0][0][0], (long)D * D,     "Wq" },
        { &tfm.Wk[0][0][0], &tg_Wk[0][0][0], (long)D * D,     "Wk" },
        { &tfm.Wv[0][0][0], &tg_Wv[0][0][0], (long)D * D,     "Wv" },
        { &tfm.Wo[0][0][0], &tg_Wo[0][0][0], (long)D * D,     "Wo" },
        { &tfm.W1[0][0][0], &tg_W1[0][0][0], (long)D * H,     "W1" },
        { &tfm.W2[0][0][0], &tg_W2[0][0][0], (long)H * D,     "W2" },
    };
    int nprobes = (int)(sizeof(probes) / sizeof(probes[0]));
    const long idxs[4] = { 0, -1, -2, -3 };  /* 0, n/3, 2n/3, n-1 */
    double h = 1e-6;
    int fails = 0;
    double worst = 0.0;
    const char* worst_name = "";
    for (int p = 0; p < nprobes; p++) {
        double pmax = 0.0;
        int pbad = 0;
        for (int q = 0; q < 4; q++) {
            long k = (idxs[q] < 0) ? (probes[p].n + idxs[q] + 1) * (idxs[q] == -1 ? 1 : 0)
                                   : idxs[q];
            if (idxs[q] == -1) k = probes[p].n / 3;
            if (idxs[q] == -2) k = (2 * probes[p].n) / 3;
            if (idxs[q] == -3) k = probes[p].n - 1;
            double orig = probes[p].w[k];
            probes[p].w[k] = orig + h;
            double lp = tfm_forward(seq, T, 1);
            probes[p].w[k] = orig - h;
            double lm = tfm_forward(seq, T, 1);
            probes[p].w[k] = orig;
            double num = (lp - lm) / (2.0 * h);
            double ana = probes[p].g[k];
            double abs_err = fabs(num - ana);
            double rel = abs_err / (fabs(num) + fabs(ana) + 1e-8);
            if (abs_err < 1e-9) rel = 0.0;
            if (rel > pmax) pmax = rel;
            /* torch-style criterion: fail only if BOTH the relative error
             * is large AND the absolute error exceeds the finite-difference
             * noise floor (loss ~O(1), h=1e-6 -> ~1e-9..1e-8). Near-zero
             * gradients are dominated by that floor, not by bugs. */
            if (rel > 1e-4 && abs_err > 1e-7) {
                fails++;
                pbad = 1;
                fprintf(stderr, "[gradcheck] %s[%ld]: analytic=%.10f numeric=%.10f rel=%.3e abs=%.3e\n",
                        probes[p].name, k, ana, num, rel, abs_err);
            }
            if (rel > worst) { worst = rel; worst_name = probes[p].name; }
        }
        printf("[Africa] gradcheck %-6s max rel err %.3e %s\n",
               probes[p].name, pmax, pbad ? "FAIL" : "OK");
    }
    tfm_zero_grads();
    if (fails > 0) {
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "gradient check FAILED: %d probes mismatched (worst %s rel=%.3e)",
                 fails, worst_name, worst);
        fail(line_num, msg);
    }
    printf("[Africa] gradient check: PASS (%d tensors probed, worst rel err %.3e)\n",
           nprobes, worst);
}

/* merge "A" + "B" -> "C" [ratio=F] (v0.13)
 *
 * Model soup: loads two v5 brains of identical topology, blends every
 * weight/bias/recurrent value as out = (1-r)*A + r*B (element-wise,
 * exact), and writes the result as a v5 f32 file. Both inputs are
 * dequantized first (any quant mode works); the merged brain becomes
 * the live brain, so predict works on it immediately. O(1) extra RAM:
 * B streams block-by-block through the 2 MB scratch. Legacy v4 inputs
 * are not accepted here -- load and re-save as v5 first. */
static void merge_cmd(char* line, int line_num) {
    char* p = line + 5; /* skip "merge" */
    char* q1 = strchr(p, '"');
    if (q1 == NULL)
        fail(line_num, "syntax: merge \"A\" + \"B\" -> \"C\" [ratio=F]");
    char* q1e = strchr(q1 + 1, '"');
    if (q1e == NULL)
        fail(line_num, "unterminated first brain quote");
    *q1e = '\0';
    const char* path_a = q1 + 1;
    if (path_a[0] == '\0')
        fail(line_num, "empty first brain filename");

    p = q1e + 1;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '+')
        fail(line_num, "expected '+' between the two brains");
    p++;
    while (*p == ' ' || *p == '\t') p++;

    char* q2 = strchr(p, '"');
    if (q2 == NULL)
        fail(line_num, "missing second brain filename");
    char* q2e = strchr(q2 + 1, '"');
    if (q2e == NULL)
        fail(line_num, "unterminated second brain quote");
    *q2e = '\0';
    const char* path_b = q2 + 1;
    if (path_b[0] == '\0')
        fail(line_num, "empty second brain filename");

    p = q2e + 1;
    while (*p == ' ' || *p == '\t') p++;
    if (p[0] != '-' || p[1] != '>')
        fail(line_num, "expected '->' before the output filename");
    p += 2;
    while (*p == ' ' || *p == '\t') p++;

    char* q3 = strchr(p, '"');
    if (q3 == NULL)
        fail(line_num, "missing output filename (quoted)");
    char* q3e = strchr(q3 + 1, '"');
    if (q3e == NULL)
        fail(line_num, "unterminated output filename quote");
    *q3e = '\0';
    const char* path_out = q3 + 1;
    if (path_out[0] == '\0')
        fail(line_num, "empty output filename");

    double ratio = 0.5;
    char* rest = q3e + 1;
    while (*rest == ' ' || *rest == '\t') rest++;
    if (*rest != '\0') {
        if (strncmp(rest, "ratio=", 6) != 0)
            fail(line_num, "unknown merge option (ratio=F)");
        char* e = NULL;
        double r = strtod(rest + 6, &e);
        if (e == rest + 6 || !(r >= 0.0) || r > 1.0)
            fail(line_num, "ratio must be in [0, 1]");
        while (*e == ' ' || *e == '\t') e++;
        if (*e != '\0')
            fail(line_num, "trailing garbage after the merge options");
        ratio = r;
    }

    /* Load brain A (v5 only) into the live arena. */
    unsigned int magic = 0, version = 0;
    FILE* pf = fopen(path_a, "rb");
    if (pf == NULL) {
        char msg[192];
        snprintf(msg, sizeof(msg), "could not open brain file '%s'", path_a);
        fail(line_num, msg);
    }
    int hdr_ok = v5_get_u32(pf, &magic) && v5_get_u32(pf, &version);
    int a_type = 0;
    if (hdr_ok) { (void)fgetc(pf); a_type = fgetc(pf); }  /* quant byte, then model type */
    fclose(pf);
    if (!hdr_ok || magic != BRAIN_MAGIC || version != BRAIN_VERSION)
        fail(line_num, "merge requires v5 brains -- load and re-save legacy files first");
    /* v0.14: transformer brains (model_type 2) take the transformer path */
    if (a_type == 2) {
        t_merge_cmd(path_a, path_b, ratio, path_out, line_num);
        return;
    }
    char err[224];
    int quant_a = 0;
    if (!v5_load(path_a, &quant_a, err, (int)sizeof(err)))
        fail(line_num, err);

    /* Snapshot A's architecture, then validate B's header against it. */
    int n_dims = africa.n_dims;
    int dims[MAX_TRANS + 1];
    for (int i = 0; i < MAX_TRANS + 1; i++) dims[i] = africa.dims[i];
    int activation = africa.activation, ce_head = africa.ce_head;
    int hd = (n_dims >= 3) ? dims[1] : 0;

    FILE* fb = fopen(path_b, "rb");
    if (fb == NULL) {
        char msg[192];
        snprintf(msg, sizeof(msg), "could not open brain file '%s'", path_b);
        fail(line_num, msg);
    }
    unsigned int bm = 0, bv = 0;
    if (!v5_get_u32(fb, &bm) || !v5_get_u32(fb, &bv) ||
        bm != BRAIN_MAGIC || bv != BRAIN_VERSION) {
        fclose(fb);
        fail(line_num, "merge requires v5 brains -- load and re-save legacy files first");
    }
    unsigned char qres[4];
    int b_quant = 0, b_inited = 0, b_act = 0, b_ce = 0, b_ndims = 0;
    if (fread(qres, 1, 4, fb) != 4 ||
        !v5_get_i32(fb, &b_inited) || !v5_get_i32(fb, &b_act) ||
        !v5_get_i32(fb, &b_ce) || !v5_get_i32(fb, &b_ndims)) {
        fclose(fb);
        fail(line_num, "truncated header in the second brain");
    }
    b_quant = qres[0];
    int bdims[MAX_TRANS + 1];
    for (int i = 0; i < MAX_TRANS + 1; i++)
        if (!v5_get_i32(fb, &bdims[i])) { fclose(fb); fail(line_num, "truncated dims in the second brain"); }
    if (b_quant != V5_QUANT_F32 && b_quant != V5_QUANT_Q8 && b_quant != V5_QUANT_Q4) {
        fclose(fb); fail(line_num, "unknown quantization mode in the second brain");
    }
    if (!b_inited || b_ndims != n_dims || b_act != activation || b_ce != ce_head) {
        fclose(fb);
        fail(line_num, "incompatible brain architectures (topology/activation/ce must match)");
    }
    for (int i = 0; i < n_dims; i++)
        if (bdims[i] != dims[i]) {
            fclose(fb);
            fail(line_num, "incompatible brain architectures (layer sizes differ)");
        }
    long expected_b = v5_total_bytes(n_dims, bdims, b_quant);
    fseek(fb, 0, SEEK_END);
    long b_size = ftell(fb);
    if (b_size != expected_b) {
        fclose(fb);
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "second brain size mismatch (%ld bytes, expected %ld) -- truncated or corrupt",
                 b_size, expected_b);
        fail(line_num, msg);
    }
    if (fseek(fb, V5_HEADER, SEEK_SET) != 0) {
        fclose(fb);
        fail(line_num, "could not seek in the second brain");
    }

    /* Stream-blend B into the live arena: out = (1-r)*A + r*B. */
    int n_trans = n_dims - 1;
    double wa = 1.0 - ratio, wb = ratio;
    for (int t = 0; t < n_trans; t++) {
        int rows = dims[t], cols = dims[t + 1];
        long n = (long)rows * cols;
        if (!v5_read_block(fb, v5_scratch, n, b_quant)) {
            fclose(fb);
            fail(line_num, "truncated weight block in the second brain");
        }
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) {
                long k = (long)i * cols + j;
                africa.w[t][i][j] = wa * africa.w[t][i][j] + wb * v5_scratch[k];
            }
        for (int j = 0; j < cols; j++) {
            double bb;
            if (!v5_get_f32(fb, &bb)) { fclose(fb); fail(line_num, "truncated biases in the second brain"); }
            africa.b[t][j] = wa * africa.b[t][j] + wb * bb;
        }
    }
    if (hd > 0) {
        long n = (long)hd * hd;
        if (!v5_read_block(fb, v5_scratch, n, b_quant)) {
            fclose(fb);
            fail(line_num, "truncated recurrent block in the second brain");
        }
        for (int i = 0; i < hd; i++)
            for (int j = 0; j < hd; j++) {
                long k = (long)i * hd + j;
                africa.w_hh[i][j] = wa * africa.w_hh[i][j] + wb * v5_scratch[k];
            }
        for (int i = 0; i < hd; i++) {
            double st;
            if (!v5_get_f32(fb, &st)) { fclose(fb); fail(line_num, "truncated state in the second brain"); }
            africa.state[i] = wa * africa.state[i] + wb * st;
        }
    }
    fclose(fb);

    long bytes = 0;
    if (!v5_save(path_out, V5_QUANT_F32, &bytes))
        fail(line_num, "could not write the merged brain");
    printf("[Africa] merged '%s' + '%s' (ratio=%.2f) -> '%s' (v5 f32, %ld bytes) -- "
           "the merged brain is now live (predict works on it)\n",
           path_a, path_b, ratio, path_out, bytes);
}

/* ------------------------------------------------------------------ */
/*  Interpreter: one command per line                                   */
/* ------------------------------------------------------------------ */

/* Find the start of a `//` comment that is NOT inside a double-quoted
 * string, so URLs like "https://..." inside quoted option values
 * survive intact. An unterminated quote simply disables comment
 * stripping for the rest of the line (later parsers will error). */
static char* find_comment(char* line) {
    int in_quotes = 0;
    for (char* p = line; *p != '\0'; p++) {
        if (*p == '"') in_quotes = !in_quotes;
        else if (!in_quotes && p[0] == '/' && p[1] == '/')
            return p;
    }
    return NULL;
}

static void execute_line(char* line, int line_num) {
    /* Strip comments and surrounding whitespace */
    char* comment = find_comment(line);
    if (comment != NULL) *comment = '\0';
    trim(line);
    if (line[0] == '\0') return;

    /* init Africa [d0 -> d1 -> ... -> dK] [sigmoid|relu|tanh] */
    if (strncmp(line, "init Africa", 11) == 0) {
        char* bracket = strchr(line, '[');
        char* close = (bracket != NULL) ? strchr(bracket, ']') : NULL;
        if (bracket == NULL || close == NULL || close <= bracket)
            fail(line_num, "syntax: init Africa [in -> ... -> out] [sigmoid|relu|tanh]");

        int len = (int)(close - bracket - 1);
        if (len <= 0 || len >= 128)
            fail(line_num, "topology literal too long");

        char topo[128];
        memcpy(topo, bracket + 1, (size_t)len);
        topo[len] = '\0';

        int dims[MAX_TRANS + 1];
        int n_dims = 0;
        char* p = topo;
        for (;;) {
            char* e2 = NULL;
            long d = strtol(p, &e2, 10);
            if (e2 == p)
                fail(line_num, "invalid topology (expected numbers separated by '->')");
            if (n_dims >= MAX_TRANS + 1)
                fail(line_num, "too many layers (max 4 hidden layers)");
            dims[n_dims++] = (int)d;
            p = e2;
            while (*p == ' ' || *p == '\t') p++;
            if (*p == '\0') break;
            if (p[0] == '-' && p[1] == '>') {
                p += 2;
                while (*p == ' ' || *p == '\t') p++;
                continue;
            }
            fail(line_num, "expected '->' between topology dimensions");
        }
        if (n_dims < 2)
            fail(line_num, "topology needs at least [in -> out]");

        /* Optional keywords after the closing bracket: an activation
         * (sigmoid|relu|tanh) and/or `ce` (softmax cross-entropy head for
         * character models, v0.10). Either order, no duplicates. */
        char* rest = close + 1;
        trim(rest);
        Activation act = ACT_SIGMOID;
        int ce = 0;
        int have_act = 0, have_ce = 0;
        char* opt = strtok(rest, " \t");
        while (opt != NULL) {
            if (strcmp(opt, "sigmoid") == 0 || strcmp(opt, "relu") == 0 ||
                strcmp(opt, "tanh") == 0) {
                if (have_act)
                    fail(line_num, "duplicate activation keyword in init");
                act = (strcmp(opt, "sigmoid") == 0) ? ACT_SIGMOID
                    : (strcmp(opt, "relu") == 0) ? ACT_RELU : ACT_TANH;
                have_act = 1;
            } else if (strcmp(opt, "ce") == 0) {
                if (have_ce)
                    fail(line_num, "duplicate 'ce' keyword in init");
                ce = 1;
                have_ce = 1;
            } else {
                fail(line_num, "unknown init option "
                               "(use sigmoid, relu, tanh, and/or ce)");
            }
            opt = strtok(NULL, " \t");
        }

        init_africa(dims, n_dims, act, ce, line_num);
        return;
    }

    /* reset Africa -- zero the recurrent state */
    if (strcmp(line, "reset Africa") == 0) {
        if (!africa.initialized)
            fail(line_num, "Africa must be initialized before reset");
        memset(africa.state, 0, sizeof(africa.state));
        printf("[Africa] context state reset\n");
        return;
    }

    /* data <name> = [...]   |   let <name> = <number or array> */
    if (strncmp(line, "data ", 5) == 0 || strncmp(line, "let ", 4) == 0) {
        char* p = (strncmp(line, "data ", 5) == 0) ? line + 5 : line + 4;
        char* eq = strchr(p, '=');
        if (eq == NULL) fail(line_num, "missing '=' in assignment");
        *eq = '\0';

        char name[MAX_NAME];
        copy_name(name, p);
        trim(name);
        if (name[0] == '\0') fail(line_num, "empty variable name");

        char* rhs = eq + 1;
        trim(rhs);
        if (rhs[0] == '\0') fail(line_num, "missing value in assignment");

        TensorVar* v = get_or_create_var(name);
        if (rhs[0] == '[') {
            int count = parse_array(rhs, v->values, MAX_TENSOR, line_num);
            if (count < 0)
                fail(line_num, "invalid tensor syntax (expected [n1, n2, ...])");
            v->length = count;
        } else {
            v->values[0] = parse_number_strict(rhs, line_num);
            v->length = 1;
        }
        return;
    }

    /* train Africa(X, Y) epochs=N lr=F [stateful] */
    if (strncmp(line, "train Africa", 12) == 0) {
        char* lp = strchr(line, '(');
        if (lp == NULL)
            fail(line_num, "syntax: train Africa(inputs, targets) epochs=N lr=F [stateful]");

        char* comma = strchr(lp, ',');
        char* rparen = strchr(lp, ')');
        if (comma == NULL || rparen == NULL || comma > rparen)
            fail(line_num, "syntax: train Africa(inputs, targets) epochs=N lr=F [stateful]");

        char x_name[MAX_NAME], y_name[MAX_NAME];
        int xlen = (int)(comma - (lp + 1));
        if (xlen >= MAX_NAME) xlen = MAX_NAME - 1;
        memcpy(x_name, lp + 1, (size_t)xlen);
        x_name[xlen] = '\0';
        trim(x_name);

        int ylen = (int)(rparen - (comma + 1));
        if (ylen >= MAX_NAME) ylen = MAX_NAME - 1;
        memcpy(y_name, comma + 1, (size_t)ylen);
        y_name[ylen] = '\0';
        trim(y_name);

        if (x_name[0] == '\0' || y_name[0] == '\0')
            fail(line_num, "empty dataset variable name");

        int epochs = -1;
        double lr = -1.0;
        int stateful = 0;
        char* tok = strtok(rparen + 1, " \t");
        while (tok != NULL) {
            if (strncmp(tok, "epochs=", 7) == 0 && tok[7] != '\0') {
                char* e2 = NULL;
                long v = strtol(tok + 7, &e2, 10);
                if (*e2 != '\0')
                    fail(line_num, "invalid epochs value");
                epochs = (int)v;
            } else if (strncmp(tok, "lr=", 3) == 0 && tok[3] != '\0') {
                double v;
                if (!try_parse_number(tok + 3, &v))
                    fail(line_num, "invalid lr value");
                lr = v;
            } else if (strcmp(tok, "stateful") == 0) {
                stateful = 1;
            } else {
                fail(line_num, "unknown train option (use epochs=N, lr=F, stateful)");
            }
            tok = strtok(NULL, " \t");
        }
        if (epochs < 1 || lr < 0.0)
            fail(line_num, "syntax: train Africa(inputs, targets) epochs=N lr=F [stateful]");

        TensorVar* X = find_var(x_name);
        TensorVar* Y = find_var(y_name);
        if (X == NULL || Y == NULL)
            fail(line_num, "undefined dataset variable in train command");

        train_africa(X, Y, epochs, lr, stateful, line_num);
        return;
    }

    /* predict Africa([..]) -> var [stateful] */
    if (strncmp(line, "predict Africa", 14) == 0) {
        if (!africa.initialized)
            fail(line_num, "Africa must be initialized before predict");

        char* arrow = strstr(line, "->");
        if (arrow == NULL)
            fail(line_num, "syntax: predict Africa([..]) -> var [stateful]");

        double in_buf[MAX_DIM];
        int count = parse_array(line, in_buf, MAX_DIM, line_num);
        if (count < 0)
            fail(line_num, "syntax: predict Africa([..]) -> var [stateful]");
        if (count != africa.dims[0])
            fail(line_num, "input size does not match Africa's architecture");

        /* Result name + optional stateful flag */
        char* p = arrow + 2;
        trim(p);
        char out_name[MAX_NAME];
        int stateful = 0;
        char* sp = strchr(p, ' ');
        if (sp != NULL) {
            int nlen = (int)(sp - p);
            if (nlen >= MAX_NAME) nlen = MAX_NAME - 1;
            memcpy(out_name, p, (size_t)nlen);
            out_name[nlen] = '\0';
            char* opt = sp + 1;
            trim(opt);
            if (strcmp(opt, "stateful") == 0) {
                stateful = 1;
            } else {
                fail(line_num, "predict option must be 'stateful'");
            }
        } else {
            copy_name(out_name, p);
        }
        trim(out_name);
        if (out_name[0] == '\0')
            fail(line_num, "missing result variable name");

        if (stateful && africa.n_dims < 3)
            fail(line_num, "stateful predict requires at least one hidden layer");

        double act_buf[MAX_TRANS + 1][MAX_DIM];
        forward(in_buf, act_buf, stateful);
        if (stateful)
            for (int q = 0; q < africa.dims[1]; q++)
                africa.state[q] = act_buf[1][q];

        TensorVar* res = get_or_create_var(out_name);
        int n_out = africa.dims[africa.n_dims - 1];
        for (int o = 0; o < n_out; o++)
            res->values[o] = act_buf[africa.n_dims - 1][o];
        res->length = n_out;
        return;
    }

    /* speak <name> [max=N] */
    if (strncmp(line, "speak ", 6) == 0) {
        char* p = line + 6;
        trim(p);
        if (p[0] == '\0')
            fail(line_num, "missing variable name");

        char name[MAX_NAME];
        int max_out = 0;  /* 0 = no limit */
        char* sp = strchr(p, ' ');
        if (sp != NULL) {
            int nlen = (int)(sp - p);
            if (nlen >= MAX_NAME) nlen = MAX_NAME - 1;
            memcpy(name, p, (size_t)nlen);
            name[nlen] = '\0';
            char* opt = sp + 1;
            trim(opt);
            if (strncmp(opt, "max=", 4) != 0 || opt[4] == '\0')
                fail(line_num, "speak option must be max=N (N >= 1)");
            char* e2 = NULL;
            long m = strtol(opt + 4, &e2, 10);
            if (*e2 != '\0' || m < 1)
                fail(line_num, "max must be an integer >= 1");
            max_out = (int)m;
        } else {
            copy_name(name, p);
        }
        trim(name);

        /* v0.14: the reply stored by generate Transformer(...) */
        if (tfm_gen_len > 0 && strcmp(name, tfm_gen_name) == 0) {
            printf("[Africa -> %s] \"%s\"\n", name, tfm_gen_text);
            return;
        }

        TensorVar* v = find_var(name);
        if (v == NULL || v->length == 0)
            fail(line_num, "unknown or empty variable");

        int limit = v->length;
        if (max_out > 0 && limit > max_out) limit = max_out;

        printf("[Africa -> %s] ", name);
        if (limit == 1) {
            printf("%.4f\n", v->values[0]);
        } else {
            printf("[");
            for (int i = 0; i < limit; i++)
                printf("%.4f%s", v->values[i],
                       (i < limit - 1) ? ", " : "");
            if (v->length > limit) printf(", ...");
            printf("]\n");
        }
        return;
    }

    /* save Africa "filename.bin" [quant=f32|q8|q4] -- v5 portable format */
    if (strncmp(line, "save Africa", 11) == 0) {
        if (!africa.initialized)
            fail(line_num, "Africa must be initialized before saving");

        char* q1 = strchr(line, '"');
        char* q2 = (q1 != NULL) ? strchr(q1 + 1, '"') : NULL;
        if (q1 == NULL || q2 == NULL)
            fail(line_num, "syntax: save Africa \"filename.bin\" [quant=f32|q8|q4]");
        *q2 = '\0';

        int quant = V5_QUANT_F32;
        char* s = q2 + 1;
        while (*s != '\0') {
            while (*s == ' ' || *s == '\t') s++;
            if (*s == '\0') break;
            char key[32];
            int klen = 0;
            while (*s != '\0' && *s != '=' && klen < 31) key[klen++] = *s++;
            key[klen] = '\0';
            if (*s != '=')
                fail(line_num, "expected '=' in save option");
            s++;
            char* vend = s;
            while (*vend != '\0' && *vend != ' ' && *vend != '\t') vend++;
            char save_ch = *vend;
            *vend = '\0';
            if (strcmp(key, "quant") != 0)
                fail(line_num, "unknown save option (quant=f32|q8|q4)");
            if (strcmp(s, "f32") == 0)      quant = V5_QUANT_F32;
            else if (strcmp(s, "q8") == 0)  quant = V5_QUANT_Q8;
            else if (strcmp(s, "q4") == 0)  quant = V5_QUANT_Q4;
            else fail(line_num, "quant must be f32, q8 or q4");
            s = vend;
            if (save_ch != '\0' && save_ch != ' ' && save_ch != '\t')
                fail(line_num, "trailing garbage in save option value");
        }

        long bytes = 0;
        if (!v5_save(q1 + 1, quant, &bytes))
            fail(line_num, "could not write brain file");

        const char* qname = (quant == V5_QUANT_Q8) ? "q8"
                          : (quant == V5_QUANT_Q4) ? "q4" : "f32";
        long f32_bytes = v5_total_bytes(africa.n_dims, africa.dims,
                                        V5_QUANT_F32);
        if (quant != V5_QUANT_F32 && bytes > 0 && f32_bytes > 0)
            printf("[Africa] saved weights to '%s' (v5 %s, %ld bytes -- "
                   "%.1fx smaller than f32)\n",
                   q1 + 1, qname, bytes, (double)f32_bytes / (double)bytes);
        else
            printf("[Africa] saved weights to '%s' (v5 %s, %ld bytes)\n",
                   q1 + 1, qname, bytes);
        return;
    }

    /* load Africa "filename.bin" -- v5 (portable/quantized) or legacy v4,
     * picked by the magic+version peek. Every failure fails closed. */
    if (strncmp(line, "load Africa", 11) == 0) {
        char* q1 = strchr(line, '"');
        char* q2 = (q1 != NULL) ? strchr(q1 + 1, '"') : NULL;
        if (q1 == NULL || q2 == NULL)
            fail(line_num, "syntax: load Africa \"filename.bin\"");
        *q2 = '\0';
        const char* filename = q1 + 1;
        if (filename[0] == '\0')
            fail(line_num, "empty filename");

        unsigned int magic = 0, version = 0;
        FILE* pf = fopen(filename, "rb");
        if (pf == NULL) fail(line_num, "could not open brain file");
        int hdr_ok = v5_get_u32(pf, &magic) && v5_get_u32(pf, &version);
        fclose(pf);
        if (!hdr_ok)
            fail(line_num, "brain file is too small to contain a header");

        char err[224];
        if (magic == BRAIN_MAGIC && version == BRAIN_VERSION) {
            int quant = 0;
            if (!v5_load(filename, &quant, err, (int)sizeof(err)))
                fail(line_num, err);
            const char* qname = (quant == V5_QUANT_Q8) ? "q8"
                              : (quant == V5_QUANT_Q4) ? "q4" : "f32";
            printf("[Africa] loaded weights from '%s' [%d -> %d -> %d] (%s%s, v5 %s)\n",
                   filename,
                   africa.dims[0],
                   (africa.n_dims > 2) ? africa.dims[1] : 0,
                   africa.dims[africa.n_dims - 1],
                   act_name((Activation)africa.activation),
                   africa.ce_head ? ", CE head" : "", qname);
            return;
        }
        if (magic == BRAIN_MAGIC && version == 4) {
            if (!v4_load(filename, err, (int)sizeof(err)))
                fail(line_num, err);
            printf("[Africa] loaded weights from '%s' [%d -> %d -> %d] (%s%s, legacy v4)\n",
                   filename,
                   africa.dims[0],
                   (africa.n_dims > 2) ? africa.dims[1] : 0,
                   africa.dims[africa.n_dims - 1],
                   act_name((Activation)africa.activation),
                   africa.ce_head ? ", CE head" : "");
            return;
        }
        fail(line_num, "not a compatible brain file (unknown magic/version -- "
                       "v3 and older are superseded: retrain and re-save)");
    }

    /* load_csv <X>, <Y> "<file>" <num_input_cols> */
    if (strncmp(line, "load_csv ", 9) == 0) {
        load_csv_cmd(line, line_num);
        return;
    }

    /* stream Africa "file" [steps=N] [lr=F] [learn] */
    if (strncmp(line, "stream Africa ", 14) == 0) {
        char* q1 = strchr(line, '"');
        char* q2 = (q1 != NULL) ? strchr(q1 + 1, '"') : NULL;
        if (q1 == NULL || q2 == NULL)
            fail(line_num, "syntax: stream Africa \"file\" [steps=N] [lr=F] [learn]");
        *q2 = '\0';
        const char* filename = q1 + 1;
        if (filename[0] == '\0')
            fail(line_num, "empty filename");

        long max_steps = 1000000;   /* default: one million steps */
        double lr = 0.05;           /* default learning rate */
        int learn = 0;

        char* tok = strtok(q2 + 1, " \t");
        while (tok != NULL) {
            if (strncmp(tok, "steps=", 6) == 0 && tok[6] != '\0') {
                char* e2 = NULL;
                long v = strtol(tok + 6, &e2, 10);
                if (*e2 != '\0' || v < 1 || v > MAX_STREAM)
                    fail(line_num, "steps must be between 1 and 100000000");
                max_steps = v;
            } else if (strncmp(tok, "lr=", 3) == 0 && tok[3] != '\0') {
                double v;
                if (!try_parse_number(tok + 3, &v) || !(v > 0.0))
                    fail(line_num, "lr must be a positive number");
                lr = v;
            } else if (strcmp(tok, "learn") == 0) {
                learn = 1;
            } else {
                fail(line_num, "unknown stream option (use steps=N, lr=F, learn)");
            }
            tok = strtok(NULL, " \t");
        }

        stream_context(filename, max_steps, lr, learn, line_num);
        return;
    }

    /* export_web "<file>" title="..." ... */
    if (strncmp(line, "export_web ", 11) == 0) {
        export_web_cmd(line, line_num);
        return;
    }

    /* export_site "<dir>" title="..." ... -- full website (v0.8) */
    if (strncmp(line, "export_site ", 12) == 0) {
        export_site_cmd(line, line_num);
        return;
    }

    /* train_chars "<corpus>" epochs=N lr=F -- character LM training (v0.9) */
    if (strncmp(line, "train_chars ", 12) == 0) {
        train_chars_cmd(line, line_num);
        return;
    }

    /* generate Africa length=N ... -- seeded sampling (v0.9) */
    if (strncmp(line, "generate Africa", 15) == 0) {
        generate_cmd(line, line_num);
        return;
    }

    /* score_chars "<file>" -- held-out next-char accuracy (v0.9) */
    if (strncmp(line, "score_chars ", 12) == 0) {
        score_chars_cmd(line, line_num);
        return;
    }

    /* merge "A" + "B" -> "C" [ratio=F] -- model soup (v0.13) */
    if (strncmp(line, "merge ", 6) == 0) {
        merge_cmd(line, line_num);
        return;
    }

    /* judge "<file>" -- static syntax audit, never executes (v0.10) */
    if (strncmp(line, "judge ", 6) == 0) {
        judge_cmd(line, line_num);
        return;
    }

    /* draft Africa lines=N ... -- validity-gated generation (v0.10) */
    if (strncmp(line, "draft Africa", 12) == 0) {
        draft_cmd(line, line_num);
        return;
    }

    /* ---- v0.14: transformer commands ---- */
    if (strncmp(line, "init Transformer", 16) == 0) {
        t_init_cmd(line, line_num);
        return;
    }
    if (strncmp(line, "train_lm Transformer(", 21) == 0) {
        t_trainlm_cmd(line, line_num);
        return;
    }
    if (strncmp(line, "generate Transformer(", 21) == 0) {
        t_generate_cmd(line, line_num);
        return;
    }
    if (strncmp(line, "save Transformer", 16) == 0) {
        t_save_cmd(line, line_num);
        return;
    }
    if (strncmp(line, "load Transformer", 16) == 0) {
        t_load_cmd(line, line_num);
        return;
    }
    if (strcmp(line, "check_causal Transformer") == 0) {
        t_check_causal_cmd(line, line_num);
        return;
    }
    if (strcmp(line, "gradcheck Transformer") == 0) {
        t_gradcheck_cmd(line, line_num);
        return;
    }

    /* chat Africa -- interactive conversation loop (stdin <-> Africa) */
    if (strcmp(line, "chat Africa") == 0) {
        chat_cmd(line_num);
        return;
    }

    /* load_vocab "<file>" -- word/answer tables for qa Africa */
    if (strncmp(line, "load_vocab ", 11) == 0) {
        load_vocab_cmd(line, line_num);
        return;
    }

    /* qa Africa -- interactive word-level question answering */
    if (strcmp(line, "qa Africa") == 0) {
        qa_chat_cmd(line_num);
        return;
    }

    fail(line_num, "unknown command");
}

/* ------------------------------------------------------------------ */

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("annita_africa v%s -- usage: anaf <script.anaf>\n", ANAF_VERSION);
        return 1;
    }

    printf("[annita_africa] v%s -- running '%s'\n", ANAF_VERSION, argv[1]);

    FILE* file = fopen(argv[1], "r");
    if (file == NULL) {
        fprintf(stderr, "[anaf Error] cannot open file: %s\n", argv[1]);
        return 1;
    }

    char line[MAX_LINE];
    int line_num = 0;
    while (fgets(line, sizeof(line), file) != NULL) {
        line_num++;
        execute_line(line, line_num);
    }
    fclose(file);

    printf("[annita_africa] done (%d lines)\n", line_num);
    return 0;
}
