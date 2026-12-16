#include "cknn.h"

#include <math.h>
#include <stdlib.h>

double cknn_distance(const double *a, const double *b, int n_features) {
    if (a == NULL || b == NULL || n_features <= 0) return -1.0;
    double sum = 0.0;
    for (int i = 0; i < n_features; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return -1.0;
        double diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sqrt(sum);
}

typedef struct {
    double distance;
    int label;
    int index;
} Neighbour;

static int compare_neighbours(const void *pa, const void *pb) {
    const Neighbour *a = (const Neighbour *)pa;
    const Neighbour *b = (const Neighbour *)pb;
    if (a->distance < b->distance) return -1;
    if (a->distance > b->distance) return 1;
    return a->index - b->index; /* deterministic order for equal distances */
}

int cknn_predict(const double *train, const int *labels, int n_samples,
                 int n_features, const double *query, int k) {
    if (train == NULL || labels == NULL || query == NULL) return -1;
    if (n_samples <= 0 || n_features <= 0) return -1;
    if (k < 1 || k > n_samples) return -1;

    Neighbour *neighbours = malloc((size_t)n_samples * sizeof(Neighbour));
    if (neighbours == NULL) return -1;

    for (int i = 0; i < n_samples; i++) {
        double d = cknn_distance(train + (size_t)i * n_features, query, n_features);
        if (d < 0.0) { /* NaN/infinite value in train or query */
            free(neighbours);
            return -1;
        }
        neighbours[i].distance = d;
        neighbours[i].label = labels[i];
        neighbours[i].index = i;
    }
    qsort(neighbours, (size_t)n_samples, sizeof(Neighbour), compare_neighbours);

    /* Majority vote among the k closest. On a tie, the label whose
       closest neighbour is nearest wins, because we only replace the
       current best on a strictly higher vote count while scanning
       from the closest neighbour outward. */
    int best_label = neighbours[0].label;
    int best_votes = 0;
    for (int i = 0; i < k; i++) {
        int votes = 0;
        for (int j = 0; j < k; j++) {
            if (neighbours[j].label == neighbours[i].label) votes++;
        }
        if (votes > best_votes) {
            best_votes = votes;
            best_label = neighbours[i].label;
        }
    }
    free(neighbours);
    return best_label;
}
