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

#define ANAF_VERSION "0.7"

/* ---- Static arena limits (memory is fixed at compile time) ---- */
#define MAX_VARS      64      /* named variables                  */
#define MAX_NAME      64      /* variable name buffer             */
#define MAX_TENSOR    4096    /* elements per tensor              */
#define MAX_DIM       64      /* max neurons in any one layer     */
#define MAX_TRANS     5       /* max weight matrices: up to 4 hidden layers */
#define MAX_LINE      512     /* source line buffer               */
#define MAX_CSV_COLS  96      /* max columns per CSV row          */
#define MAX_WORD_LEN  24      /* max vocabulary word length       */
#define MAX_ANSWER_LEN 160    /* max Q&A answer text length       */
#define MAX_ANSWERS   16      /* max Q&A answers (output layer)   */
#define MAX_STREAM    100000000L  /* hard cap on streamed steps  */

/* ---- Brain file format (versioned, magic-prefixed) ---- */
#define BRAIN_MAGIC   0x414E4146u   /* "ANAF" */
#define BRAIN_VERSION 3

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

            act_buf[t + 1][j] = is_output ? sigmoid(sum)
                                          : act_apply((Activation)africa.activation, sum);
        }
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

    /* Output-layer deltas: err * sigmoid'(y) */
    double loss = 0.0;
    for (int o = 0; o < africa.dims[n_trans]; o++) {
        double err = target[o] - pred[o];
        loss += err * err;
        delta[n_trans][o] = err * pred[o] * (1.0 - pred[o]);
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

static void init_africa(const int* dims, int n_dims, Activation act, int line_num) {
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
    printf("] (%s%s)\n", act_name(act), n_dims >= 3 ? ", recurrent state ready" : "");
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
    if (button[0] == '\0') strcpy(button, "Ask Africa");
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
        fprintf(f, "<p class=\"hint\">This brain was trained live by annita_africa itself "
                   "(final loss %.6f) &mdash; no frameworks were involved.</p>\n", last_loss);
    else
        fprintf(f, "<p class=\"hint\">This brain was loaded from a previously trained file.</p>\n");

    /* ---- Playground: QA chat, numeric chat, or card form ---- */
    int chat_layout = (strcmp(layout, "chat") == 0);
    if (chat_layout && qa_mode) {
        fprintf(f,
"<section class=\"card\">\n"
"<h2>Ask Africa questions live</h2>\n"
"<p class=\"hint\">Every question you send runs Africa's trained word knowledge "
"through a generated forward pass in your browser -- with an honest confidence "
"floor. Nothing is sent anywhere.</p>\n"
"<div id=\"chatLog\" class=\"chat-log\">\n"
"<div class=\"msg africa\">Hi, I'm Africa -- ask me a question in words. "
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
"<h2>Talk to Africa live</h2>\n"
"<p class=\"hint\">A real conversation: every message you send runs Africa's trained "
"weights with its recurrent memory carried across turns -- all inside your browser. "
"Nothing is sent anywhere.</p>\n"
"<div id=\"chatLog\" class=\"chat-log\">\n"
"<div class=\"msg africa\">Hi, I'm Africa. Send me numbers and I'll respond -- "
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
"<h2>Test Africa live</h2>\n"
"<p class=\"hint\">Runs entirely in your browser: your %d inputs feed Africa's real "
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
"<li><strong>Transparent</strong> &mdash; Africa's exact weights are in this page's source</li>\n"
"</ul>\n"
"<footer>\n");
    if (link[0] != '\0') {
        char lesc[256], tesc[128];
        html_escape(link, lesc, (int)sizeof(lesc));
        html_escape(link_text, tesc, (int)sizeof(tesc));
        fprintf(f, "Built with <a href=\"%s\">annita_africa</a> &middot; <a href=\"%s\">%s</a> &middot; GPLv3\n",
                lesc, lesc, tesc);
    } else {
        fprintf(f, "Built with annita_africa &middot; GPLv3\n");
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

        /* Optional activation keyword after the closing bracket */
        char* rest = close + 1;
        trim(rest);
        Activation act = ACT_SIGMOID;
        if (rest[0] != '\0') {
            if (strcmp(rest, "sigmoid") == 0)      act = ACT_SIGMOID;
            else if (strcmp(rest, "relu") == 0)    act = ACT_RELU;
            else if (strcmp(rest, "tanh") == 0)    act = ACT_TANH;
            else
                fail(line_num, "unknown activation (use sigmoid, relu, or tanh)");
        }

        init_africa(dims, n_dims, act, line_num);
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

    /* save Africa "filename.bin" */
    if (strncmp(line, "save Africa", 11) == 0) {
        if (!africa.initialized)
            fail(line_num, "Africa must be initialized before saving");

        char* q1 = strchr(line, '"');
        char* q2 = (q1 != NULL) ? strchr(q1 + 1, '"') : NULL;
        if (q1 == NULL || q2 == NULL)
            fail(line_num, "syntax: save Africa \"filename.bin\"");
        *q2 = '\0';

        FILE* f = fopen(q1 + 1, "wb");
        if (f == NULL) fail(line_num, "could not open file for writing");
        if (fwrite(&africa, sizeof(AfricaBrain), 1, f) != 1) {
            fclose(f);
            fail(line_num, "could not write brain file");
        }
        fclose(f);
        printf("[Africa] saved weights to '%s' (%lu bytes)\n",
               q1 + 1, (unsigned long)sizeof(AfricaBrain));
        return;
    }

    /* load Africa "filename.bin" */
    if (strncmp(line, "load Africa", 11) == 0) {
        char* q1 = strchr(line, '"');
        char* q2 = (q1 != NULL) ? strchr(q1 + 1, '"') : NULL;
        if (q1 == NULL || q2 == NULL)
            fail(line_num, "syntax: load Africa \"filename.bin\"");
        *q2 = '\0';

        FILE* f = fopen(q1 + 1, "rb");
        if (f == NULL) fail(line_num, "could not open brain file");

        /* Size-check first so old-format brains get a clear message */
        fseek(f, 0, SEEK_END);
        long file_size = ftell(f);
        fclose(f);
        if (file_size < (long)sizeof(AfricaBrain)) {
            char msg[192];
            snprintf(msg, sizeof(msg),
                     "brain file is from an older version or truncated "
                     "(%ld bytes, expected at least %lu) -- retrain and re-save",
                     file_size, (unsigned long)sizeof(AfricaBrain));
            fail(line_num, msg);
        }
        if (file_size > (long)sizeof(AfricaBrain)) {
            char msg[192];
            snprintf(msg, sizeof(msg),
                     "brain file has unexpected trailing bytes (%ld bytes, "
                     "expected exactly %lu) -- file is corrupt",
                     file_size, (unsigned long)sizeof(AfricaBrain));
            fail(line_num, msg);
        }

        f = fopen(q1 + 1, "rb");
        if (f == NULL) fail(line_num, "could not re-open brain file");
        AfricaBrain loaded;
        if (fread(&loaded, sizeof(loaded), 1, f) != 1) {
            fclose(f);
            fail(line_num, "corrupted brain file (could not read)");
        }
        fclose(f);

        /* Validate the file before trusting it */
        if (loaded.magic != BRAIN_MAGIC || loaded.version != BRAIN_VERSION)
            fail(line_num, "not a compatible brain file (v0.1/v0.2 brains are "
                           "incompatible -- retrain and re-save)");
        if (!loaded.initialized ||
            loaded.n_dims < 2 || loaded.n_dims > MAX_TRANS + 1)
            fail(line_num, "file is not a valid Africa brain");
        for (int i = 0; i < loaded.n_dims; i++)
            if (loaded.dims[i] < 1 || loaded.dims[i] > MAX_DIM)
                fail(line_num, "file is not a valid Africa brain (layer size out of range)");
        if (loaded.activation < ACT_SIGMOID || loaded.activation > ACT_TANH)
            fail(line_num, "file is not a valid Africa brain (unknown activation)");

        /* Sanity-check every persisted double in the used regions:
         * corruption must never reach training or inference. */
        const char* corrupted = brain_corruption(&loaded);
        if (corrupted != NULL) {
            char msg[160];
            snprintf(msg, sizeof(msg), "brain file rejected: %s", corrupted);
            fail(line_num, msg);
        }

        africa = loaded;
        printf("[Africa] loaded weights from '%s' [%d -> %d -> %d] (%s)\n",
               q1 + 1,
               africa.dims[0],
               (africa.n_dims > 2) ? africa.dims[1] : 0,
               africa.dims[africa.n_dims - 1],
               act_name((Activation)africa.activation));
        return;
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
