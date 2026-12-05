@echo off
rem Re-creates EVERY number shown to faculty, with the answer model in .env (GROQ_API_KEY) - about 60-90 minutes
rem (Groq free tier: ~8,000 tokens/min, so LLM runs wait on rate limits - LLM_MAX_RETRIES, default 6).
rem Results: docs\NUMBERS.md (summary) and the individual reports in docs\.
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo [1/11] automated tests (long)...
"%PY%" -m pytest tests -q -p no:cacheprovider > tests\eval\pytest_summary.txt 2>&1
echo [2/11] evaluation set...            & "%PY%" scripts\run_eval.py
echo [3/11] 8-category test set...       & "%PY%" scripts\run_test_set.py
echo [4/11] quality checklist...         & "%PY%" scripts\verify_checklist.py
echo [5/11] product facts...             & "%PY%" scripts\verify_products.py
echo [6/11] benchmark...                 & "%PY%" scripts\run_benchmark.py
echo [7/11] held-out set A (tuning set): extractive, LLM before Fix 3, LLM now...
"%PY%" scripts\run_heldout.py --set A --extractive
"%PY%" scripts\run_heldout.py --set A --prompt before-fix3
"%PY%" scripts\run_heldout.py --set A
rem set B is NOT rerun: it has been used in both modes already, its reports are kept as they are
echo [8/11] held-out set C (final, unseen): extractive and LLM...
"%PY%" scripts\run_heldout.py --set C --extractive
"%PY%" scripts\run_heldout.py --set C
echo [9/11] sentiment held-out...        & "%PY%" scripts\eval_sentiment.py
echo [10/11] RAG trace + LLM check...    & "%PY%" scripts\rag_trace.py & "%PY%" scripts\verify_llm.py
echo [11/11] demo rehearsal...           & "%PY%" scripts\demo_check.py
"%PY%" scripts\collect_numbers.py
echo.
echo Done. Open docs\NUMBERS.md
pause
