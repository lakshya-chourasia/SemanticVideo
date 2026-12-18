# Checkpoint 4  /  Repeated search

Keep all four public videos and add these final requests. Return a single answers.json for every public query. Some final queries depend on event order. Use evidence across frames where needed and return the timestamp of the requested event. Your program will also run against a separate collection after submission.

Choose one bottleneck in indexing or repeated search. Make one measured improvement. Preserve a baseline run with exactly the same device, query list, resolution policy (unless it is the variable being tested) and inputs. Document any trade-off in evidence quality. No particular speedup is required.

Report the number of indexed frames, time to build the index, on-disk size, cold start and warm median and p95 latency. For warm measurements, run at least three passes of the full public query list after one warm-up, time individual queries and disclose caching. Include feature extraction and any verification in the relevant timings. If you use a GPU, synchronize it before reading times.

Submit the runnable snapshot, dependency file, all public answers, baseline and final measurements, tests and a short report of at most two pages or equivalent Markdown. Include two timestamped failure analyses and the AI log. Describe a suggestion you accepted, changed or rejected and the evidence behind that decision. Keep the same two commands. Ensure new queries work without source edits and the original MP4s stay outside the repository.
