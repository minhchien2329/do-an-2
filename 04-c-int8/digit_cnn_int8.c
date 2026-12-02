/* Build: gcc -O2 -o digit_cnn_int8.exe digit_cnn_int8.c -lm */
#include <stdint.h>
#include <inttypes.h>
#define DIGIT_CNN_IDX_ONLY
#include "../02-c-fp32/digit_cnn.c"

typedef struct {
    int8_t weight[16 * 16 * 9];
    int32_t bias[16];
    uint32_t shift;
} Int8Layer;

static Int8Layer layers[4];
static int8_t input_lut[256];

static void read_exact(FILE *file, void *output, size_t size) {
    if (fread(output, 1, size, file) != size) {
        fprintf(stderr, "Invalid or truncated INT8 weight file\n");
        exit(EXIT_FAILURE);
    }
}

static int32_t read_le32(FILE *file) {
    uint8_t bytes[4];
    read_exact(file, bytes, sizeof bytes);
    uint32_t value = (uint32_t)bytes[0] | (uint32_t)bytes[1] << 8 |
        (uint32_t)bytes[2] << 16 | (uint32_t)bytes[3] << 24;
    return value <= INT32_MAX ? (int32_t)value : (int32_t)((int64_t)value - 4294967296LL);
}

static void load_int8(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        exit(EXIT_FAILURE);
    }
    char magic[4];
    read_exact(file, magic, sizeof magic);
    if (memcmp(magic, "TDQ1", 4) != 0) {
        fprintf(stderr, "Unknown INT8 weight format\n");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < 3; ++i) {
        int32_t shift = read_le32(file);
        if (shift < 0 || shift > 30) exit(EXIT_FAILURE);
        layers[i].shift = (uint32_t)shift;
    }
    int32_t logits_exp = read_le32(file);
    read_exact(file, input_lut, sizeof input_lut);
    const int fan_in[] = {9, 72, 144, FC_IN};
    const int channels[] = {8, 16, 16, NCLASS};
    for (int i = 0; i < 4; ++i) {
        read_exact(file, layers[i].weight, (size_t)fan_in[i] * channels[i]);
        for (int c = 0; c < channels[i]; ++c) {
            int32_t bias = read_le32(file);
            const int bound = fan_in[i] * 128 * 128;
            if (bias < -INT32_MAX + bound || bias > INT32_MAX - bound)
                exit(EXIT_FAILURE);
            layers[i].bias[c] = bias;
        }
    }
    if (fgetc(file) != EOF || ferror(file)) exit(EXIT_FAILURE);
    fclose(file);
    printf("INT8 weights: %s | real logit = integer logit * 2^(%" PRId32 ")\n", path, logits_exp);
}

/* ReLU and round-to-nearest-even before saturation to signed INT8. */
static int8_t requantize(int32_t value, uint32_t shift) {
    if (value <= 0) return 0;
    uint32_t positive = (uint32_t)value;
    uint32_t result = positive >> shift;
    if (shift != 0) {
        uint32_t half = UINT32_C(1) << (shift - 1);
        uint32_t remainder = positive & ((half << 1) - 1);
        result += remainder > half || (remainder == half && (result & 1));
    }
    return (int8_t)(result > 127 ? 127 : result);
}

static void conv_pool_int8(const int8_t *input, int cin, int size,
                          const Int8Layer *layer, int cout, int8_t *output) {
    int8_t activation[C1_OUT * IMG * IMG];
    for (int o = 0; o < cout; ++o)
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x) {
                int32_t sum = layer->bias[o];
                for (int c = 0; c < cin; ++c)
                    for (int ky = 0; ky < 3; ++ky)
                        for (int kx = 0; kx < 3; ++kx) {
                            int iy = y + ky - 1, ix = x + kx - 1;
                            if (iy < 0 || iy >= size || ix < 0 || ix >= size) continue;
                            sum += input[(c * size + iy) * size + ix] *
                                layer->weight[((o * cin + c) * 3 + ky) * 3 + kx];
                        }
                activation[(o * size + y) * size + x] = requantize(sum, layer->shift);
            }
    int pooled = size / 2;
    for (int c = 0; c < cout; ++c)
        for (int y = 0; y < pooled; ++y)
            for (int x = 0; x < pooled; ++x) {
                int start = (c * size + 2 * y) * size + 2 * x;
                int8_t max = activation[start];
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        int8_t value = activation[start + dy * size + dx];
                        if (value > max) max = value;
                    }
                output[(c * pooled + y) * pooled + x] = max;
            }
}

static int forward_int8(const unsigned char *pixels, int32_t logits[NCLASS]) {
    int8_t input[IMG * IMG], p1[C1_OUT * 14 * 14], p2[C2_OUT * 7 * 7], p3[FC_IN];
    for (int i = 0; i < IMG * IMG; ++i) input[i] = input_lut[pixels[i]];
    conv_pool_int8(input, 1, IMG, &layers[0], C1_OUT, p1);
    conv_pool_int8(p1, C1_OUT, 14, &layers[1], C2_OUT, p2);
    conv_pool_int8(p2, C2_OUT, 7, &layers[2], C3_OUT, p3);
    int best = 0;
    for (int o = 0; o < NCLASS; ++o) {
        int32_t sum = layers[3].bias[o];
        for (int i = 0; i < FC_IN; ++i)
            sum += p3[i] * layers[3].weight[o * FC_IN + i];
        logits[o] = sum;
        if (sum > logits[best]) best = o;
    }
    return best;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4) {
        fprintf(stderr, "Usage: %s weights.bin [sample_index] [expected_predictions.txt]\n", argv[0]);
        return EXIT_FAILURE;
    }
    load_int8(argv[1]);
    int n;
    unsigned char *images = load_images("data/MNIST/raw/t10k-images-idx3-ubyte", &n);
    unsigned char *labels = load_labels("data/MNIST/raw/t10k-labels-idx1-ubyte", n);
    long sample = 0;
    if (argc >= 3) {
        char *end;
        sample = strtol(argv[2], &end, 10);
        if (end == argv[2] || *end || sample < 0 || sample >= n) {
            fprintf(stderr, "Invalid sample index\n");
            return EXIT_FAILURE;
        }
    }
    FILE *expected = argc == 4 ? fopen(argv[3], "r") : NULL;
    if (argc == 4 && !expected) {
        perror(argv[3]);
        return EXIT_FAILURE;
    }
    int correct = 0, mismatches = 0;
    for (int i = 0; i < n; ++i) {
        int32_t logits[NCLASS];
        int prediction = forward_int8(images + (size_t)i * IMG * IMG, logits);
        if (i == sample) {
            printf("Sample #%d: true=%u predicted=%d\nINT32 logits:", i, (unsigned)labels[i], prediction);
            for (int k = 0; k < NCLASS; ++k) printf(" %" PRId32, logits[k]);
            puts("");
        }
        correct += prediction == labels[i];
        if (expected) {
            int reference;
            if (fscanf(expected, "%d", &reference) != 1 || reference != prediction) ++mismatches;
        }
    }
    printf("MNIST test: %d/%d correct | accuracy %.2f%%\n", correct, n, 100.0 * correct / n);
    if (expected) {
        char extra;
        if (fscanf(expected, " %c", &extra) == 1 || ferror(expected)) ++mismatches;
        fclose(expected);
        printf("Reference prediction mismatches: %d\n", mismatches);
    }
    free(images);
    free(labels);
    return mismatches ? EXIT_FAILURE : EXIT_SUCCESS;
}
