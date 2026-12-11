/* Run from the repository root. Reference outputs come from step-4 C. */
#define main digit_cnn_int8_cli
#include "../04-c-int8/digit_cnn_int8.c"
#undef main

int main(void) {
    load_int8("03-ptq-qat-int8/weights_qat_int8.bin");
    int n;
    unsigned char *images = load_images("data/MNIST/raw/t10k-images-idx3-ubyte", &n);
    unsigned char *labels = load_labels("data/MNIST/raw/t10k-labels-idx1-ubyte", n);
    if (n < 10) return EXIT_FAILURE;
    FILE *f = fopen("05-rtl-vivado/network_vectors.mem", "w");
    if (!f) { perror("network_vectors.mem"); return EXIT_FAILURE; }
    for (int layer = 0; layer < 3; ++layer)
        fprintf(f, "%08" PRIx32 "\n", layers[layer].shift);
    const int weights[] = {72, 1152, 2304, 1440};
    const int biases[] = {8, 16, 16, 10};
    for (int layer = 0; layer < 4; ++layer)
        for (int i = 0; i < weights[layer]; ++i)
            fprintf(f, "%08x\n", (unsigned)(uint8_t)layers[layer].weight[i]);
    for (int layer = 0; layer < 4; ++layer)
        for (int i = 0; i < biases[layer]; ++i)
            fprintf(f, "%08" PRIx32 "\n", (uint32_t)layers[layer].bias[i]);
    for (int sample = 0; sample < 10; ++sample) {
        const unsigned char *image = images + sample * 784;
        int32_t logits[10];
        int prediction = forward_int8(image, logits);
        for (int i = 0; i < 784; ++i)
            fprintf(f, "%08x\n", (unsigned)(uint8_t)input_lut[image[i]]);
        for (int i = 0; i < 10; ++i)
            fprintf(f, "%08" PRIx32 "\n", (uint32_t)logits[i]);
        fprintf(f, "%08x\n%08x\n", (unsigned)prediction, (unsigned)labels[sample]);
    }
    free(images);
    free(labels);
    return fclose(f) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
