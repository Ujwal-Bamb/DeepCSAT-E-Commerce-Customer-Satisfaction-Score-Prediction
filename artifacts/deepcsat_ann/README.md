# DeepCSAT Primary ANN Deployment Artifacts

Prediction scenario: predict CSAT Score (1-5) after support interaction completes and before survey submission.

Inference flow: Raw input -> build_features() -> preprocessor.joblib -> DeepCSATNet (model.pt) -> Predicted CSAT + 5 probabilities.

Excluded fields: Customer Remarks, Survey_response_Date, survey_lag_hr, has_remarks, Unique id, Order_id, connected_handling_time.
