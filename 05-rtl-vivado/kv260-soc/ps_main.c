/* Vitis standalone on Cortex-A53. Base address verified in kv260_system.tcl. */
#include <stdint.h>
#include "xil_io.h"
#include "xil_printf.h"
#include "sleep.h"
#include "da2_vectors.h"

#define BASE 0xA0000000U
#define START 0x00U
#define STATUS 0x04U
#define PREDICTION 0x08U
#define LOGITS 0x20U
#define LOAD 0x1000U
#define BUSY 1U
#define DONE 2U

int main(void) {
    if (Xil_In32(BASE + STATUS) & BUSY) {
        xil_printf("Accelerator already busy\r\n");
        return 1;
    }
    for (unsigned i = 0; i < 5021; ++i)
        Xil_Out32(BASE + LOAD + 4U * (784U + i), da2_model[i]);
    for (unsigned i = 0; i < 784; ++i)
        Xil_Out32(BASE + LOAD + 4U * i, da2_image[i]);
    Xil_Out32(BASE + START, 1U);

    for (unsigned ms = 0; ms < 1000; ++ms) {
        if (Xil_In32(BASE + STATUS) & DONE) {
            unsigned prediction = Xil_In32(BASE + PREDICTION);
            unsigned matches = 0;
            for (unsigned i = 0; i < 10; ++i) {
                uint32_t logit = Xil_In32(BASE + LOGITS + 4U * i);
                matches += logit == da2_logits[i];
                xil_printf("logit[%u]=%d\r\n", i, (int32_t)logit);
            }
            xil_printf("Label=%u PL=%u C=%u logits=%u/10\r\n",
                       DA2_LABEL, prediction, DA2_EXPECTED, matches);
            return prediction == DA2_EXPECTED && matches == 10 ? 0 : 1;
        }
        usleep(1000);
    }
    xil_printf("Timeout waiting for PL done\r\n");
    return 1;
}
