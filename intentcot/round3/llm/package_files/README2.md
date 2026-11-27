# Round 3 LLM package 2 (test stage)

Unpack next to package 1 in `/home/user/redblue_round3_llm_20261031/`, then:

```bash
cd /home/user/redblue_round3_llm_20261031
sha256sum -c r3_llm_pkg2_*.tar.sha256 && tar xf r3_llm_pkg2_*.tar
bash r3_llm_pkg2_*/start2.sh formal test_01
cat test_01/run_status.json
```

- 10 jobs on GPU0-2 (never GPU3): the 9 selected A1 adapters (`plan.json`, SHA checked before loading) and A7.
- Each job first re-scores 48 validation rows and compares with the stored R3-03 scores; more than 2 changed
  predictions stops the job.
- Output: `test_01.tar` + `test_01.tar.sha256` (adapters are not copied).
