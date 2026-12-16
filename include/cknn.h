#ifndef CKNN_H
#define CKNN_H

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Predict the label of one query point with k-nearest neighbours.
 *
 * train:  row-major matrix with n_samples rows and n_features columns
 * labels: n_samples integer labels
 * query:  n_features values
 * k:      number of neighbours to vote (1..n_samples)
 *
 * Returns the winning label, or -1 when any argument is invalid
 * (NULL pointer, non-positive size, k out of range, or a NaN/infinite
 * value in train or query). Ties are broken by the closest neighbour
 * among the tied labels, so results are deterministic.
 */
int cknn_predict(const double *train, const int *labels, int n_samples,
                 int n_features, const double *query, int k);

/* Euclidean distance between two vectors; -1.0 on invalid input. */
double cknn_distance(const double *a, const double *b, int n_features);

#ifdef __cplusplus
}
#endif

#endif /* CKNN_H */
