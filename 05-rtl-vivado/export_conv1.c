/* Run from the repository root. Reuses the exact step-4 C implementation. */
#define main digit_cnn_int8_cli
#include "../04-c-int8/digit_cnn_int8.c"
#undef main

int main(void) {
    load_int8("03-ptq-qat-int8/weights_qat_int8.bin");
    int n;
    unsigned char *images = load_images("data/MNIST/raw/t10k-images-idx3-ubyte", &n);
    if (n < 1) return EXIT_FAILURE;
    int8_t input[784], output[1568];
    for (int i = 0; i < 784; ++i) input[i] = input_lut[images[i]];
    free(images);
    conv_pool_int8(input, 1, 28, &layers[0], 8, output);

    FILE *f = fopen("05-rtl-vivado/conv1_sample0.mem", "w");
    if (!f) { perror("conv1_sample0.mem"); return EXIT_FAILURE; }
    fprintf(f, "%08" PRIx32 "\n", layers[0].shift);
    for (int i = 0; i < 784; ++i) fprintf(f, "%08x\n", (unsigned)(uint8_t)input[i]);
    for (int i = 0; i < 72; ++i) fprintf(f, "%08x\n", (unsigned)(uint8_t)layers[0].weight[i]);
    for (int i = 0; i < 8; ++i) fprintf(f, "%08" PRIx32 "\n", (uint32_t)layers[0].bias[i]);
    for (int i = 0; i < 1568; ++i) fprintf(f, "%08x\n", (unsigned)(uint8_t)output[i]);
    return fclose(f) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
