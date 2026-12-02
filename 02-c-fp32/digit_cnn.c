/*
 * digit_cnn.c - Chạy suy luận (inference) của TinyDigitCNN bằng C thuần, không dùng Python.
 *
 * Kiến trúc (giống bản PyTorch trong train_modern_digit_resnet.py):
 *   conv1 3x3 (1->8)   + ReLU + MaxPool2 : 1x28x28 -> 8x14x14
 *   conv2 3x3 (8->16)  + ReLU + MaxPool2 : 8x14x14 -> 16x7x7
 *   conv3 3x3 (16->16) + ReLU + MaxPool2 : 16x7x7  -> 16x3x3  (7/2 làm tròn xuống = 3)
 *   flatten 144 -> Dense 10 (logits) -> softmax
 *
 * Biên dịch:  gcc -O2 -o digit_cnn.exe digit_cnn.c -lm
 * Chạy:
 *   digit_cnn.exe              -> bảng tham số + đánh giá toàn bộ 10.000 ảnh test
 *   digit_cnn.exe <chỉ số>     -> thêm chi tiết một ảnh test (ASCII, logits, xác suất)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define IMG 28
#define NCLASS 10
#define MNIST_MEAN 0.1307f
#define MNIST_STD  0.3081f

/* ---- Kích thước từng lớp ---- */
#define C1_OUT 8
#define C2_OUT 16
#define C3_OUT 16
#define FC_IN  (C3_OUT * 3 * 3) /* 144 */

/* ---- Trọng số (đọc từ weights.bin) ---- */
static float conv1_w[C1_OUT][1][3][3],      conv1_b[C1_OUT];
static float conv2_w[C2_OUT][C1_OUT][3][3], conv2_b[C2_OUT];
static float conv3_w[C3_OUT][C2_OUT][3][3], conv3_b[C3_OUT];
static float fc_w[NCLASS][FC_IN],           fc_b[NCLASS];

/* Đọc đúng n số float từ file, báo lỗi nếu thiếu */
static void read_floats(FILE *f, float *dst, size_t n, const char *name) {
    if (fread(dst, sizeof(float), n, f) != n) {
        fprintf(stderr, "Loi: weights.bin thieu du lieu o lop %s\n", name);
        exit(1);
    }
}

static void load_weights(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Khong mo duoc %s (hay chay export_weights.py truoc)\n", path); exit(1); }
    read_floats(f, &conv1_w[0][0][0][0], sizeof conv1_w / sizeof(float), "conv1.weight");
    read_floats(f, conv1_b, C1_OUT, "conv1.bias");
    read_floats(f, &conv2_w[0][0][0][0], sizeof conv2_w / sizeof(float), "conv2.weight");
    read_floats(f, conv2_b, C2_OUT, "conv2.bias");
    read_floats(f, &conv3_w[0][0][0][0], sizeof conv3_w / sizeof(float), "conv3.weight");
    read_floats(f, conv3_b, C3_OUT, "conv3.bias");
    read_floats(f, &fc_w[0][0], sizeof fc_w / sizeof(float), "logits.weight");
    read_floats(f, fc_b, NCLASS, "logits.bias");
    float extra;
    if (fread(&extra, sizeof(float), 1, f) == 1)
        fprintf(stderr, "Canh bao: weights.bin con du lieu thua\n");
    fclose(f);
}

/* ---- Các phép toán của mạng ---- */

/* Conv 3x3, stride 1, padding 1, cộng bias, rồi ReLU.
   in: [cin][h][w]   w: [cout][cin][3][3]   out: [cout][h][w] */
static void conv3x3_relu(const float *in, int cin, int h, int w,
                         const float *wt, const float *bias, int cout, float *out) {
    for (int o = 0; o < cout; o++)
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                float s = bias[o];
                for (int c = 0; c < cin; c++)
                    for (int ky = 0; ky < 3; ky++)
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = y + ky - 1, ix = x + kx - 1;
                            if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue; /* padding = 0 */
                            s += in[(c * h + iy) * w + ix] * wt[((o * cin + c) * 3 + ky) * 3 + kx];
                        }
                out[(o * h + y) * w + x] = s > 0.0f ? s : 0.0f; /* ReLU */
            }
}

/* MaxPool 2x2, stride 2; kích thước ra = h/2, w/2 (làm tròn xuống) */
static void maxpool2(const float *in, int c, int h, int w, float *out) {
    int oh = h / 2, ow = w / 2;
    for (int k = 0; k < c; k++)
        for (int y = 0; y < oh; y++)
            for (int x = 0; x < ow; x++) {
                float m = in[(k * h + 2 * y) * w + 2 * x];
                for (int dy = 0; dy < 2; dy++)
                    for (int dx = 0; dx < 2; dx++) {
                        float v = in[(k * h + 2 * y + dy) * w + 2 * x + dx];
                        if (v > m) m = v;
                    }
                out[(k * oh + y) * ow + x] = m;
            }
}

/* Chạy cả mạng cho một ảnh 28x28 (giá trị 0..255), trả về logits[10] */
static void forward(const unsigned char *pixels, float *logits) {
    static float x0[1 * 28 * 28], a1[C1_OUT * 28 * 28], p1[C1_OUT * 14 * 14];
    static float a2[C2_OUT * 14 * 14], p2[C2_OUT * 7 * 7];
    static float a3[C3_OUT * 7 * 7], p3[FC_IN];

    for (int i = 0; i < IMG * IMG; i++)
        x0[i] = ((float)pixels[i] / 255.0f - MNIST_MEAN) / MNIST_STD; /* giống Normalize của PyTorch */

    conv3x3_relu(x0, 1, 28, 28, &conv1_w[0][0][0][0], conv1_b, C1_OUT, a1);
    maxpool2(a1, C1_OUT, 28, 28, p1);
    conv3x3_relu(p1, C1_OUT, 14, 14, &conv2_w[0][0][0][0], conv2_b, C2_OUT, a2);
    maxpool2(a2, C2_OUT, 14, 14, p2);
    conv3x3_relu(p2, C2_OUT, 7, 7, &conv3_w[0][0][0][0], conv3_b, C3_OUT, a3);
    maxpool2(a3, C3_OUT, 7, 7, p3); /* p3 đã ở dạng phẳng [c][y][x] = 144 phần tử, giống nn.Flatten */

    for (int k = 0; k < NCLASS; k++) {
        float s = fc_b[k];
        for (int i = 0; i < FC_IN; i++) s += fc_w[k][i] * p3[i];
        logits[k] = s;
    }
}

static void softmax(const float *logits, float *probs) {
    float m = logits[0], sum = 0.0f;
    for (int i = 1; i < NCLASS; i++) if (logits[i] > m) m = logits[i];
    for (int i = 0; i < NCLASS; i++) { probs[i] = expf(logits[i] - m); sum += probs[i]; }
    for (int i = 0; i < NCLASS; i++) probs[i] /= sum;
}

static int argmax(const float *v) {
    int b = 0;
    for (int i = 1; i < NCLASS; i++) if (v[i] > v[b]) b = i;
    return b;
}

/* ---- Đọc MNIST (định dạng IDX, số nguyên big-endian) ---- */
static unsigned int be32(FILE *f) {
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) { fprintf(stderr, "Loi doc file IDX\n"); exit(1); }
    return ((unsigned)b[0] << 24) | ((unsigned)b[1] << 16) | ((unsigned)b[2] << 8) | b[3];
}

static unsigned char *load_images(const char *path, int *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Khong mo duoc %s\n", path); exit(1); }
    if (be32(f) != 2051) { fprintf(stderr, "%s khong phai file anh IDX\n", path); exit(1); }
    *n = (int)be32(f);
    unsigned rows = be32(f), cols = be32(f);
    if (rows != IMG || cols != IMG) { fprintf(stderr, "Kich thuoc anh khong phai 28x28\n"); exit(1); }
    size_t total = (size_t)*n * IMG * IMG;
    unsigned char *buf = malloc(total);
    if (!buf || fread(buf, 1, total, f) != total) { fprintf(stderr, "Loi doc anh\n"); exit(1); }
    fclose(f);
    return buf;
}

static unsigned char *load_labels(const char *path, int expect_n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Khong mo duoc %s\n", path); exit(1); }
    if (be32(f) != 2049) { fprintf(stderr, "%s khong phai file nhan IDX\n", path); exit(1); }
    int n = (int)be32(f);
    if (n != expect_n) { fprintf(stderr, "So nhan (%d) khac so anh (%d)\n", n, expect_n); exit(1); }
    unsigned char *buf = malloc(n);
    if (!buf || fread(buf, 1, n, f) != (size_t)n) { fprintf(stderr, "Loi doc nhan\n"); exit(1); }
    fclose(f);
    return buf;
}

/* ---- Hiển thị ---- */
static void print_model_table(void) {
    int p1 = C1_OUT * 1 * 9 + C1_OUT;
    int p2 = C2_OUT * C1_OUT * 9 + C2_OUT;
    int p3 = C3_OUT * C2_OUT * 9 + C3_OUT;
    int p4 = NCLASS * FC_IN + NCLASS;
    printf("==================================================================\n");
    printf(" TinyDigitCNN - THONG SO MO HINH\n");
    printf("==================================================================\n");
    printf(" %-10s %-18s %-14s %8s\n", "Lop", "Phep toan", "Dau ra", "Tham so");
    printf(" ------------------------------------------------------------\n");
    printf(" %-10s %-18s %-14s %8d\n", "conv1", "Conv3x3 1->8,ReLU", "8 x 28 x 28", p1);
    printf(" %-10s %-18s %-14s %8d\n", "pool1", "MaxPool 2x2", "8 x 14 x 14", 0);
    printf(" %-10s %-18s %-14s %8d\n", "conv2", "Conv3x3 8->16,ReLU", "16 x 14 x 14", p2);
    printf(" %-10s %-18s %-14s %8d\n", "pool2", "MaxPool 2x2", "16 x 7 x 7", 0);
    printf(" %-10s %-18s %-14s %8d\n", "conv3", "Conv3x3 16->16,ReLU", "16 x 7 x 7", p3);
    printf(" %-10s %-18s %-14s %8d\n", "pool3", "MaxPool 2x2", "16 x 3 x 3", 0);
    printf(" %-10s %-18s %-14s %8d\n", "flatten", "Flatten", "144", 0);
    printf(" %-10s %-18s %-14s %8d\n", "logits", "Dense 144->10", "10", p4);
    printf(" ------------------------------------------------------------\n");
    int total = p1 + p2 + p3 + p4;
    printf(" Tong tham so: %d  (%.2f KB, float32)\n", total, total * 4.0 / 1024.0);

    /* Thống kê thực tế của các trọng số đã nạp */
    const float *all[4] = { &conv1_w[0][0][0][0], &conv2_w[0][0][0][0], &conv3_w[0][0][0][0], &fc_w[0][0] };
    const int cnt[4] = { C1_OUT * 9, C2_OUT * C1_OUT * 9, C3_OUT * C2_OUT * 9, NCLASS * FC_IN };
    const char *nm[4] = { "conv1.w", "conv2.w", "conv3.w", "logits.w" };
    printf("\n %-10s %10s %10s %10s\n", "Trong so", "min", "max", "mean");
    for (int l = 0; l < 4; l++) {
        float mn = all[l][0], mx = all[l][0]; double sum = 0;
        for (int i = 0; i < cnt[l]; i++) {
            if (all[l][i] < mn) mn = all[l][i];
            if (all[l][i] > mx) mx = all[l][i];
            sum += all[l][i];
        }
        printf(" %-10s %10.4f %10.4f %10.4f\n", nm[l], mn, mx, sum / cnt[l]);
    }
    printf("\n");
}

static void show_sample(const unsigned char *img, int label, int idx) {
    const char *chars = " .:-=+*#%@";
    float logits[NCLASS], probs[NCLASS];
    forward(img, logits);
    softmax(logits, probs);
    printf("==================================================================\n");
    printf(" ANH TEST #%d (nhan that: %d)\n", idx, label);
    printf("==================================================================\n");
    for (int y = 0; y < IMG; y++) {
        for (int x = 0; x < IMG; x++) {
            char c = chars[img[y * IMG + x] * 9 / 255];
            putchar(c); putchar(c);
        }
        putchar('\n');
    }
    int pred = argmax(logits);
    printf("\n %-6s %10s %10s\n", "Chu so", "Logit", "Xac suat");
    for (int k = 0; k < NCLASS; k++)
        printf(" %-6d %10.4f %9.2f%% %s\n", k, logits[k], probs[k] * 100.0f, k == pred ? "<-- du doan" : "");
    printf("\n Du doan: %d  | Nhan that: %d  -> %s\n\n", pred, label, pred == label ? "DUNG" : "SAI");
}

#ifndef DIGIT_CNN_IDX_ONLY
int main(int argc, char **argv) {
    const char *dir = "data/MNIST/raw/";
    char img_path[256], lbl_path[256];
    snprintf(img_path, sizeof img_path, "%st10k-images-idx3-ubyte", dir);
    snprintf(lbl_path, sizeof lbl_path, "%st10k-labels-idx1-ubyte", dir);

    load_weights("02-c-fp32/weights.bin");
    print_model_table();

    int n;
    unsigned char *images = load_images(img_path, &n);
    unsigned char *labels = load_labels(lbl_path, n);

    if (argc > 1) {
        int idx = atoi(argv[1]);
        if (idx < 0 || idx >= n) { fprintf(stderr, "Chi so phai trong [0, %d]\n", n - 1); return 1; }
        show_sample(images + (size_t)idx * IMG * IMG, labels[idx], idx);
    }

    /* Đánh giá toàn bộ tập test */
    static int cm[NCLASS][NCLASS]; /* cm[that][dudoan] */
    int correct = 0;
    for (int i = 0; i < n; i++) {
        float logits[NCLASS];
        forward(images + (size_t)i * IMG * IMG, logits);
        int pred = argmax(logits);
        cm[labels[i]][pred]++;
        if (pred == labels[i]) correct++;
    }

    printf("==================================================================\n");
    printf(" DANH GIA TREN %d ANH TEST\n", n);
    printf("==================================================================\n");
    printf(" Dung: %d | Sai: %d | Accuracy: %.2f%%\n\n", correct, n - correct, 100.0 * correct / n);

    printf(" %-8s %12s %10s %10s %8s\n", "Chu so", "Precision(%)", "Recall(%)", "F1(%)", "So mau");
    double sp = 0, sr = 0, sf = 0;
    for (int k = 0; k < NCLASS; k++) {
        int tp = cm[k][k], fp = 0, fn = 0;
        for (int j = 0; j < NCLASS; j++) { if (j != k) { fp += cm[j][k]; fn += cm[k][j]; } }
        double p = (tp + fp) ? (double)tp / (tp + fp) : 0.0;
        double r = (tp + fn) ? (double)tp / (tp + fn) : 0.0;
        double f = (p + r) > 0 ? 2 * p * r / (p + r) : 0.0;
        sp += p; sr += r; sf += f;
        printf(" %-8d %12.2f %10.2f %10.2f %8d\n", k, p * 100, r * 100, f * 100, tp + fn);
    }
    printf(" %-8s %12.2f %10.2f %10.2f %8d\n\n", "TB", sp * 10, sr * 10, sf * 10, n);

    printf(" Ma tran nham lan (hang = nhan that, cot = du doan):\n      ");
    for (int j = 0; j < NCLASS; j++) printf("%6d", j);
    printf("\n");
    for (int i = 0; i < NCLASS; i++) {
        printf(" %4d ", i);
        for (int j = 0; j < NCLASS; j++) printf("%6d", cm[i][j]);
        printf("\n");
    }

    free(images);
    free(labels);
    return 0;
}
#endif
