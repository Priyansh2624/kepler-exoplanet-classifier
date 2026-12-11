# Evaluation of the supplied model

The validation-selected score threshold was displayed as **0.756423**. The evaluator uses its full-precision value internally. Both runs reported the same counts. Precision, recall and F1 in [metrics.csv](metrics.csv) are calculated from those counts.

On the held-out test set, 3 of 32 flags were labelled hosts, and 3 of 5 labelled hosts were recovered. A false positive here means a flagged star with a negative dataset label.
