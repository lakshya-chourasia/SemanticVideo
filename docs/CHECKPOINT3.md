# Checkpoint 3 / When should search return nothing?

Use V1–V4 with the seven new queries, for a total of 20. Some requests describe absent objects or events; others are plausible near-matches with incorrect details. Save your previous system's results before changing it.

Add a way to reject requests with no matching evidence. Return {"id":"demo","status":"NOT_FOUND"} for a missing match. Use the original FOUND format for genuine matches.

Briefly explain your rejection rule and how you selected it. Compare baseline and improved results across all 20 queries, including false matches rejected and genuine matches lost. You may label a small calibration subset; identify it and evaluate separately on examples you did not tune against. Assess results using visible evidence. Rejecting every query earns zero positive-retrieval points.

Submit your repository snapshot, baseline and updated results, rejection/calibration notes and the agent log.
