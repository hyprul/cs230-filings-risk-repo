"""Central configuration. Edit paths / years here only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"            # raw + intermediate data
ART = ROOT / "artifacts"        # trained models, predictions, results
REPORT_DIR = ROOT.parent / "milestone"   # where results_table.tex / figures are written

# SEC requires a descriptive User-Agent with contact info on every request.
SEC_USER_AGENT = "Sean Huang donsean@stanford.edu"
SEC_SLEEP = 0.12               # stay under SEC's 10 requests/second limit

# Years of 10-K filings. EDGAR-CORPUS covers up to 2020; newer years come from EDGAR-CRAWLER.
FIRST_FILING_YEAR = 2011
LAST_CORPUS_YEAR = 2020
LAST_FILING_YEAR = 2025
EDGAR_CORPUS_HF_ID = "c3po-ai/edgar-corpus"   # formerly eloukas/edgar-corpus
CRAWLER_OUTPUT_DIR = DATA / "edgar-crawler" / "EXTRACTED_FILINGS"

# Point-in-time S&P 500 membership CSV (columns: date, tickers), e.g. from
# https://github.com/fja05680/sp500  ("S&P 500 Historical Components & Changes(...).csv")
SP500_MEMBERSHIP_CSV = DATA / "sp500_historical_components.csv"

# Text encoder: FinBERT pretrained on 10-K/10-Q, earnings calls, analyst reports (Huang et al. 2023)
ENCODER_ID = "yiyanghkust/finbert-pretrain"
SECTIONS = ["item_1A", "item_7"]      # Risk Factors, MD&A
CHUNK_TOKENS = 510                     # + [CLS]/[SEP] = 512
MAX_CHUNKS_PER_SECTION = 64            # caps very long sections (compute)

# Panel construction
HORIZON_DAYS = 63                      # ~one quarter of trading days
MAX_FILING_AGE_DAYS = 456              # ignore filings older than ~15 months at decision time

# Time-based splits on the decision date
TRAIN_YEARS = range(2012, 2021)        # decisions 2012-2020 (first year needs a prior filing)
VAL_YEARS = range(2021, 2023)
TEST_YEARS = range(2023, 2026)

# Training (project decisions: PyTorch, Adam-family optimizer, Xavier init, regularization)
SEED = 230
INIT = "xavier"                        # "xavier" or "kaiming" (kaiming is the textbook match for ReLU)
ACTIVATION = "relu"
HIDDEN = [256, 64]
DROPOUT = 0.2
LR = 1e-3
WEIGHT_DECAY = 1e-4                    # AdamW = Adam with decoupled L2 weight decay
BATCH_SIZE = 512
MAX_EPOCHS = 200
PATIENCE = 15                          # early stopping on validation loss

# Sharpe-loss (stretch) model
SHARPE_TEMP = 1.0
SHARPE_KL_BETA = 0.05                  # weight on KL(w || inverse-vol reference portfolio)
SHARPE_TURNOVER_LAMBDA = 0.01

for p in (DATA, ART):
    p.mkdir(parents=True, exist_ok=True)
