/*
 * ============================================================
 *  annita_africa v0.1  --  anaf.c
 *
 *  A tiny, standalone interpreter for the annita_africa
 *  (.anaf) language. Zero external dependencies: standard C
 *  only (stdio, stdlib, string, math, ctype).
 *
 *  Design pillars:
 *    - Static arena memory with strict bounds checking
 *    - No pointers, no dynamic allocation, no imports
 *    - Africa: 2-layer network [in -> hid -> out],
 *      sigmoid activation, real backpropagation training
 *
 *  Build:   gcc anaf.c -O2 -o anaf.exe
 *  Run:     anaf.exe xor.anaf
 * ============================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>

#define ANAF_VERSION "0.2"

/* ---- Static arena limits (memory is fixed at compile time) ---- */
#define MAX_VARS      64     /* max named variables              */
#define MAX_NAME      64     /* max variable name length         */
#define MAX_TENSOR    1024   /* max elements per tensor          */
#define MAX_IN        32     /* max network input neurons        */
#define MAX_HID       32     /* max hidden neurons               */
#define MAX_OUT       16     /* max network output neurons       */
#define MAX_LINE      512    /* max source line length           */
#define MAX_CSV_COLS  64     /* max columns per CSV row          */

typedef struct {
    char   name[MAX_NAME];
    double values[MAX_TENSOR];
    int    length;
} TensorVar;

/* Africa: a 2-layer network with sigmoid activation. */
typedef struct {
    int initialized;
    int in_size;
    int hid_size;
    int out_size;
    double w_ih[MAX_IN][MAX_HID];   /* input  -> hidden weights */
    double b_h[MAX_HID];            /* hidden biases            */
    double w_ho[MAX_HID][MAX_OUT];  /* hidden -> output weights */
    double b_o[MAX_OUT];            /* output biases            */
} AfricaBrain;

static TensorVar   vars[MAX_VARS];
static int         var_count = 0;
static AfricaBrain africa;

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
/*  Africa's neural engine                                              */
/* ------------------------------------------------------------------ */

static double sigmoid(double x) {
    if (x < -45.0) return 0.0;
    if (x >  45.0) return 1.0;
    return 1.0 / (1.0 + exp(-x));
}

static double dsigmoid(double y) {
    return y * (1.0 - y);
}

static void forward_pass(const double* input, double* hidden, double* output) {
    for (int h = 0; h < africa.hid_size; h++) {
        double sum = africa.b_h[h];
        for (int i = 0; i < africa.in_size; i++)
            sum += input[i] * africa.w_ih[i][h];
        hidden[h] = sigmoid(sum);
    }
    for (int o = 0; o < africa.out_size; o++) {
        double sum = africa.b_o[o];
        for (int h = 0; h < africa.hid_size; h++)
            sum += hidden[h] * africa.w_ho[h][o];
        output[o] = sigmoid(sum);
    }
}

static void init_africa(int in_s, int hid_s, int out_s, int line_num) {
    if (in_s <= 0 || in_s > MAX_IN ||
        hid_s <= 0 || hid_s > MAX_HID ||
        out_s <= 0 || out_s > MAX_OUT)
        fail(line_num, "network dimensions invalid or exceed static bounds");

    srand(42);  /* deterministic weights: reproducible runs */
    africa.initialized = 0;
    africa.in_size  = in_s;
    africa.hid_size = hid_s;
    africa.out_size = out_s;

    for (int i = 0; i < in_s; i++)
        for (int h = 0; h < hid_s; h++)
            africa.w_ih[i][h] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;

    for (int h = 0; h < hid_s; h++) {
        africa.b_h[h] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
        for (int o = 0; o < out_s; o++)
            africa.w_ho[h][o] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
    }

    for (int o = 0; o < out_s; o++)
        africa.b_o[o] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;

    africa.initialized = 1;
    printf("[Africa] initialized [%d -> %d -> %d] in static memory\n",
           in_s, hid_s, out_s);
}

static void train_africa(TensorVar* X, TensorVar* Y, int epochs, double lr, int line_num) {
    if (!africa.initialized)
        fail(line_num, "Africa must be initialized before training");
    if (epochs <= 0)
        fail(line_num, "epochs must be a positive integer");
    if (!(lr > 0.0))
        fail(line_num, "lr must be a positive number");

    if (X->length % africa.in_size != 0 || Y->length % africa.out_size != 0)
        fail(line_num, "dataset dimensions do not match Africa's architecture");

    int samples = X->length / africa.in_size;
    if (samples != Y->length / africa.out_size)
        fail(line_num, "input sample count does not match target sample count");

    double hidden[MAX_HID], output[MAX_OUT];
    double delta_o[MAX_OUT], delta_h[MAX_HID];
    int report_every = epochs / 10;
    if (report_every < 1) report_every = 1;

    for (int e = 1; e <= epochs; e++) {
        double epoch_loss = 0.0;

        for (int s = 0; s < samples; s++) {
            const double* x_row = &X->values[s * africa.in_size];
            const double* y_row = &Y->values[s * africa.out_size];

            forward_pass(x_row, hidden, output);

            /* Output layer error signals */
            for (int o = 0; o < africa.out_size; o++) {
                double err = y_row[o] - output[o];
                epoch_loss += err * err;
                delta_o[o] = err * dsigmoid(output[o]);
            }
            /* Backpropagate error into the hidden layer */
            for (int h = 0; h < africa.hid_size; h++) {
                double err = 0.0;
                for (int o = 0; o < africa.out_size; o++)
                    err += delta_o[o] * africa.w_ho[h][o];
                delta_h[h] = err * dsigmoid(hidden[h]);
            }
            /* Gradient descent: output weights and biases */
            for (int h = 0; h < africa.hid_size; h++)
                for (int o = 0; o < africa.out_size; o++)
                    africa.w_ho[h][o] += lr * delta_o[o] * hidden[h];
            for (int o = 0; o < africa.out_size; o++)
                africa.b_o[o] += lr * delta_o[o];
            /* Gradient descent: input->hidden weights and biases */
            for (int i = 0; i < africa.in_size; i++)
                for (int h = 0; h < africa.hid_size; h++)
                    africa.w_ih[i][h] += lr * delta_h[h] * x_row[i];
            for (int h = 0; h < africa.hid_size; h++)
                africa.b_h[h] += lr * delta_h[h];
        }

        if (e == epochs || e % report_every == 0)
            printf("[Africa] epoch %d/%d  loss=%.6f\n",
                   e, epochs, epoch_loss / samples);
    }

    printf("[Africa] training complete: %d samples, %d epochs, lr=%.3f\n",
           samples, epochs, lr);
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
    if (endp == q2 + 1 || n_in < 1)
        fail(line_num, "expected number of input columns after filename");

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
                    fclose(f);
                    fail(line_num, "CSV row has too many columns (max 64)");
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
/*  Interpreter: one command per line                                   */
/* ------------------------------------------------------------------ */

static void execute_line(char* line, int line_num) {
    /* Strip comments and surrounding whitespace */
    char* comment = strstr(line, "//");
    if (comment != NULL) *comment = '\0';
    trim(line);
    if (line[0] == '\0') return;

    /* init Africa [in -> hidden -> out] */
    if (strncmp(line, "init Africa", 11) == 0) {
        int in_s = 0, hid_s = 0, out_s = 0;
        char* bracket = strchr(line, '[');
        if (bracket == NULL ||
            sscanf(bracket, "[%d -> %d -> %d]", &in_s, &hid_s, &out_s) != 3)
            fail(line_num, "syntax: init Africa [in -> hidden -> out]");
        init_africa(in_s, hid_s, out_s, line_num);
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

    /* train Africa(inputs, targets) epochs=N lr=F */
    if (strncmp(line, "train Africa", 12) == 0) {
        char* lp = strchr(line, '(');
        char x_name[MAX_NAME], y_name[MAX_NAME];
        int epochs = 0;
        double lr = 0.0;
        if (lp == NULL ||
            sscanf(lp, "(%63[^,], %63[^)]) epochs=%d lr=%lf",
                   x_name, y_name, &epochs, &lr) != 4)
            fail(line_num, "syntax: train Africa(inputs, targets) epochs=N lr=F");
        trim(x_name);
        trim(y_name);

        TensorVar* X = find_var(x_name);
        TensorVar* Y = find_var(y_name);
        if (X == NULL || Y == NULL)
            fail(line_num, "undefined dataset variable in train command");

        train_africa(X, Y, epochs, lr, line_num);
        return;
    }

    /* predict Africa([..]) -> var */
    if (strncmp(line, "predict Africa", 14) == 0) {
        if (!africa.initialized)
            fail(line_num, "Africa must be initialized before predict");

        char* arrow = strstr(line, "->");
        if (arrow == NULL)
            fail(line_num, "syntax: predict Africa([..]) -> var");

        double in_buf[MAX_IN];
        int count = parse_array(line, in_buf, MAX_IN, line_num);
        if (count < 0)
            fail(line_num, "syntax: predict Africa([..]) -> var");
        if (count != africa.in_size)
            fail(line_num, "input size does not match Africa's architecture");

        char out_name[MAX_NAME];
        copy_name(out_name, arrow + 2);
        trim(out_name);
        if (out_name[0] == '\0')
            fail(line_num, "missing result variable name");

        double hidden[MAX_HID], output[MAX_OUT];
        forward_pass(in_buf, hidden, output);

        TensorVar* res = get_or_create_var(out_name);
        for (int o = 0; o < africa.out_size; o++)
            res->values[o] = output[o];
        res->length = africa.out_size;
        return;
    }

    /* speak <var> */
    if (strncmp(line, "speak ", 6) == 0) {
        char name[MAX_NAME];
        copy_name(name, line + 6);
        trim(name);

        TensorVar* v = find_var(name);
        if (v == NULL || v->length == 0)
            fail(line_num, "unknown or empty variable");

        printf("[Africa -> %s] ", name);
        if (v->length == 1) {
            printf("%.4f\n", v->values[0]);
        } else {
            printf("[");
            for (int i = 0; i < v->length; i++)
                printf("%.4f%s", v->values[i],
                       (i < v->length - 1) ? ", " : "");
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
        printf("[Africa] saved weights to '%s'\n", q1 + 1);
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

        AfricaBrain loaded;
        if (fread(&loaded, sizeof(loaded), 1, f) != 1) {
            fclose(f);
            fail(line_num, "corrupted or truncated brain file");
        }
        fclose(f);

        /* Validate the file before trusting it */
        if (!loaded.initialized ||
            loaded.in_size  <= 0 || loaded.in_size  > MAX_IN ||
            loaded.hid_size <= 0 || loaded.hid_size > MAX_HID ||
            loaded.out_size <= 0 || loaded.out_size > MAX_OUT)
            fail(line_num, "file is not a valid Africa brain");

        africa = loaded;
        printf("[Africa] loaded weights from '%s' [%d -> %d -> %d]\n",
               q1 + 1, africa.in_size, africa.hid_size, africa.out_size);
        return;
    }

    /* load_csv <X>, <Y> "<file>" <num_input_cols> */
    if (strncmp(line, "load_csv ", 9) == 0) {
        load_csv_cmd(line, line_num);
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
