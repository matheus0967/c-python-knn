#include <math.h>
#include <stdio.h>

#include "cknn.h"

static int failures = 0;

#define CHECK(name, condition)                                       \
    do {                                                             \
        if (condition) {                                             \
            printf("[PASS] %s\n", name);                              \
        } else {                                                     \
            printf("[FAIL] %s\n", name);                              \
            failures++;                                              \
        }                                                            \
    } while (0)

int main(void) {
    double train[] = {0, 0, 0, 1, 1, 0, 10, 10, 10, 11, 11, 10};
    int labels[] = {0, 0, 0, 1, 1, 1};
    double near_zero[] = {0.2, 0.1};
    double near_ten[] = {10.4, 10.2};
    double with_nan[] = {NAN, 0.0};

    CHECK("predicts cluster 0", cknn_predict(train, labels, 6, 2, near_zero, 3) == 0);
    CHECK("predicts cluster 1", cknn_predict(train, labels, 6, 2, near_ten, 3) == 1);
    CHECK("k=0 rejected", cknn_predict(train, labels, 6, 2, near_zero, 0) == -1);
    CHECK("k too large rejected", cknn_predict(train, labels, 6, 2, near_zero, 7) == -1);
    CHECK("NULL rejected", cknn_predict(NULL, labels, 6, 2, near_zero, 3) == -1);
    CHECK("NaN query rejected", cknn_predict(train, labels, 6, 2, with_nan, 3) == -1);
    CHECK("distance 3-4-5", fabs(cknn_distance((double[]){0, 0}, (double[]){3, 4}, 2) - 5.0) < 1e-9);
    CHECK("distance invalid", cknn_distance(NULL, near_zero, 2) == -1.0);

    if (failures == 0) printf("\nAll C tests passed.\n");
    return failures == 0 ? 0 : 1;
}
