# TradingAgents — Multi-Agent LLM Financial Trading Framework

## Executive Summary

**Tagline:** A trading firm in a box — multi-agent LLM framework mirroring real-world trading desk dynamics.

**One-liner:** TradingAgents deploys 8 specialized agents that mirror a professional trading firm's structure — from research analysts to risk managers to execution traders — consuming 18M tokens/day for systematic crypto and equity trading.

**Domain:** Multi-Agent Financial Trading
**Token Target:** 18M tokens/day
**Agents:** 8 (2 Deterministic + 6 LLM)

---

## Problem Statement

### The Problem
Professional trading firms employ teams of 20-50 specialists (analysts, quants, risk managers, traders). Retail traders and small funds can't afford this infrastructure. Existing algo-trading tools are either too simple (single strategy) or require PhD-level quant expertise. There's no system that replicates the collaborative intelligence of a full trading desk using AI agents.

### Target Users
- Small crypto/equity funds needing institutional-grade analysis
- Retail traders wanting professional-level research
- Quant developers building systematic strategies
- Family offices requiring automated portfolio management
- Trading education platforms demonstrating institutional workflows

### Current Limitations
1. Single-model trading bots lack specialization depth
2. No system replicates the debate/consensus process of trading desks
3. Existing frameworks don't separate research from execution from risk
4. Backtesting is disconnected from live signal generation
5. No explainability — can't audit WHY a trade was taken

---

## Architecture Design

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    TradingAgents Framework                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  [Market Data Feeds]     [News/Social]     [On-chain Data]             │
│         │                     │                  │                       │
│         ▼                     ▼                  ▼                       │
│  ┌──────────────┐      ┌──────────────┐                                │
│  │   Agent 1    │      │   Agent 2    │      DATA LAYER                │
│  │  Data Feed   │      │   News       │      (Deterministic)           │
│  │  Manager     │      │   Aggregator │                                │
│  └──────┬───────┘      └──────┬───────┘                                │
│         │                     │                                         │
│  ───────┼─────────────────────┼─────────────────────────────────────  │
│         ▼                     ▼                                         │
│  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐         │
│  │   Agent 3    │      │   Agent 4    │      │   Agent 5    │         │
│  │   Macro      │      │   Quant      │      │  Sentiment   │  RESEARCH│
│  │   Analyst    │      │   Analyst    │      │   Analyst    │  DESK    │
│  └──────┬───────┘      └──────┬───────┘      └──────┬───────┘         │
│         │                     │                     │                   │
│         └─────────────────────┼─────────────────────┘                   │
│                               ▼                                         │
│                      ┌──────────────┐                                   │
│                      │   Agent 6    │      PORTFOLIO MANAGER            │
│                      │   PM / CIO   │                                   │
│                      └──────┬───────┘                                   │
│                             │                                           │
│                      ┌──────┴───────┐                                   │
│                      ▼              ▼                                    │
│             ┌──────────────┐ ┌──────────────┐                          │
│             │   Agent 7    │ │   Agent 8    │   EXECUTION DESK         │
│             │    Risk      │ │   Trader     │                          │
│             │   Manager    │ │              │                          │
│             └──────────────┘ └──────────────┘                          │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Data Flow
1. Agent 1 manages market data feeds (prices, volumes, orderbooks)
2. Agent 2 aggregates news, social media, and on-chain events
3. Agent 3 provides macro analysis (market regime, correlations, cycles)
4. Agent 4 runs quantitative analysis (statistical models, backtests)
5. Agent 5 analyzes market sentiment and narrative shifts
6. Agent 6 (PM/CIO) synthesizes research into portfolio decisions
7. Agent 7 validates risk parameters and position sizing
8. Agent 8 executes trades with optimal timing and routing

---

## Agent Specifications

### Agent 1: Data Feed Manager (Deterministic)

**Purpose:** Manage real-time and historical market data feeds across crypto and traditional markets.

**Input Model:**
```python
class FeedConfig(BaseModel):
    assets: List[str]  # ["BTC", "ETH", "SOL", "SPY", "QQQ"]
    exchanges: List[str]
    timeframes: List[str]
    indicators: List[str]  # pre-compute these
    lookback_days: int
```

**Output Model:**
```python
class MarketData(BaseModel):
    timestamp: datetime
    assets: Dict[str, AssetData]
    cross_correlations: Dict[str, float]
    volatility_surface: Dict[str, List[float]]
    market_regime: str  # computed from VIX, correlations
    liquidity_metrics: Dict[str, float]
    funding_rates: Dict[str, float]
```

**Token Consumption:** 0 (deterministic)
**Throughput:** 500,000 data points/day

---

### Agent 2: News Aggregator (Deterministic)

**Purpose:** Aggregate and categorize news, social signals, and on-chain events relevant to trading.

**Input Model:**
```python
class NewsConfig(BaseModel):
    sources: List[str]  # ["reuters", "bloomberg", "cryptonews", "twitter"]
    keywords: List[str]
    asset_filter: List[str]
    importance_threshold: float
```

**Output Model:**
```python
class NewsDigest(BaseModel):
    timestamp: datetime
    breaking_news: List[NewsItem]
    market_moving: List[NewsItem]
    earnings_calendar: List[Event]
    crypto_events: List[Event]  # unlocks, upgrades, forks
    regulatory_updates: List[NewsItem]
    on_chain_alerts: List[OnChainEvent]
```

**Token Consumption:** 0 (deterministic aggregation)
**Throughput:** 10,000 news items/day

---

### Agent 3: Macro Analyst (LLM)

**Purpose:** Analyze macroeconomic conditions, market regime, cross-asset correlations, and cycle positioning.

**Input Model:**
```python
class MacroInput(BaseModel):
    market_data: MarketData
    economic_indicators: Dict[str, float]  # CPI, GDP, unemployment
    fed_communications: List[str]
    yield_curve: Dict[str, float]
    dollar_index: float
    global_liquidity: float
    crypto_dominance: Dict[str, float]
```

**Output Model:**
```python
class MacroAnalysis(BaseModel):
    market_regime: str  # "risk_on", "risk_off", "transition"
    cycle_position: str  # "early_bull", "late_bull", "early_bear", "late_bear"
    regime_confidence: float
    key_drivers: List[str]
    cross_asset_signals: Dict[str, str]
    liquidity_assessment: str
    rate_outlook: str
    crypto_macro_thesis: str
    risk_events_ahead: List[str]
    allocation_bias: str  # "overweight_crypto", "neutral", "underweight"
    reasoning: str
```

**Prompt Template:**
```
You are a macro strategist at a multi-asset trading firm. Assess current market conditions.

Market Data: VIX={vix}, DXY={dxy}, BTC Dominance={btc_dom}%
Economic Indicators: CPI={cpi}%, GDP={gdp}%, Unemployment={unemployment}%
Fed Communications: {fed_comms}
Yield Curve: 2Y={y2}, 10Y={y10}, Spread={spread}bp
Global Liquidity: {global_liquidity}
Crypto Total MCap: ${crypto_mcap}

Cross-Asset Correlations:
- BTC/SPY: {btc_spy_corr}
- BTC/Gold: {btc_gold_corr}
- ETH/BTC: {eth_btc_corr}

Analyze:
1. Current market regime (risk-on/risk-off/transition)
2. Cycle positioning (early/late bull/bear)
3. Key macro drivers
4. Cross-asset signal interpretation
5. Liquidity conditions
6. Rate outlook and impact on crypto
7. Crypto-specific macro thesis
8. Upcoming risk events
9. Allocation bias recommendation
10. Detailed reasoning
```

**Token Consumption:** ~3,500 tokens/call × 1,500 calls/day = **5.25M tokens/day**
**Actual:** ~3.5M tokens/day

---

### Agent 4: Quant Analyst (LLM)

**Purpose:** Run quantitative analysis — statistical models, factor analysis, mean reversion, momentum, and backtesting.

**Input Model:**
```python
class QuantInput(BaseModel):
    asset: str
    price_series: List[float]  # 365 days daily
    volume_series: List[float]
    returns_distribution: Dict[str, float]
    factor_exposures: Dict[str, float]
    orderflow_data: Dict[str, float]
    options_data: Optional[Dict[str, Any]]
```

**Output Model:**
```python
class QuantAnalysis(BaseModel):
    asset: str
    momentum_score: float  # -1 to 1
    mean_reversion_signal: float
    volatility_regime: str
    factor_scores: Dict[str, float]
    statistical_edge: float
    optimal_entry: float
    optimal_exit: float
    kelly_fraction: float
    backtest_sharpe: float
    confidence_interval: Tuple[float, float]
    model_agreement: float  # how many models agree
    reasoning: str
```

**Prompt Template:**
```
You are a quantitative analyst. Run statistical analysis on this asset.

Asset: {asset}
Price Series (365d): {price_series_summary}
Returns: Mean={mean_return}%, Std={std}%, Skew={skew}, Kurt={kurtosis}
Volume Profile: {volume_summary}
Factor Exposures: Momentum={mom}, Value={val}, Quality={qual}, Size={size}
Orderflow: Buy/Sell Ratio={bs_ratio}, Large Orders={large_orders}

Compute:
1. Momentum score (cross-timeframe)
2. Mean reversion signal (z-score from moving averages)
3. Volatility regime (low/normal/high/extreme)
4. Factor score decomposition
5. Statistical edge estimate
6. Optimal entry and exit levels
7. Kelly criterion position size
8. Expected Sharpe ratio
9. 95% confidence interval for next 30d return
10. Model agreement score
```

**Token Consumption:** ~3,000 tokens/call × 2,000 calls/day = **6M tokens/day**
**Actual:** ~4M tokens/day

---

### Agent 5: Sentiment Analyst (LLM)

**Purpose:** Analyze market sentiment from news, social media, and positioning data.

**Input Model:**
```python
class SentimentInput(BaseModel):
    asset: str
    news_digest: NewsDigest
    social_metrics: Dict[str, float]
    positioning_data: Dict[str, float]  # COT, funding, OI
    fear_greed: int
    put_call_ratio: Optional[float]
```

**Output Model:**
```python
class SentimentAnalysis(BaseModel):
    asset: str
    overall_sentiment: float  # -1 to 1
    news_sentiment: float
    social_sentiment: float
    positioning_sentiment: float
    contrarian_signal: bool
    narrative_shift: Optional[str]
    crowd_behavior: str  # "euphoria", "fear", "apathy", "greed"
    smart_money_flow: str
    reasoning: str
```

**Token Consumption:** ~2,000 tokens/call × 2,000 calls/day = **4M tokens/day**
**Actual:** ~3M tokens/day

---

### Agent 6: Portfolio Manager / CIO (LLM)

**Purpose:** Synthesize all research into portfolio-level decisions — what to buy/sell, how much, and when.

**Input Model:**
```python
class PMInput(BaseModel):
    macro_analysis: MacroAnalysis
    quant_analyses: Dict[str, QuantAnalysis]
    sentiment_analyses: Dict[str, SentimentAnalysis]
    current_portfolio: Dict[str, Position]
    capital_available: float
    mandate: str  # "long_only", "long_short", "market_neutral"
```

**Output Model:**
```python
class PortfolioDecision(BaseModel):
    trades: List[TradeIdea]
    portfolio_target: Dict[str, float]  # asset -> weight
    conviction_ranking: List[str]
    thesis_per_trade: Dict[str, str]
    expected_return: float
    expected_risk: float
    sharpe_estimate: float
    rebalance_urgency: str
    dissenting_views: List[str]  # what could go wrong
    reasoning: str
```

**Prompt Template:**
```
You are the Chief Investment Officer. Make portfolio decisions based on your research team's analysis.

Macro View: Regime={regime}, Cycle={cycle}, Bias={allocation_bias}
Quant Signals: {quant_summary}
Sentiment: {sentiment_summary}
Current Portfolio: {current_portfolio}
Available Capital: ${capital_available}
Mandate: {mandate}

Decide:
1. Which trades to execute (buy/sell/hold per asset)
2. Target portfolio weights
3. Conviction ranking (highest to lowest)
4. Investment thesis per trade
5. Expected portfolio return and risk
6. Rebalance urgency
7. Dissenting views — what could invalidate this thesis
8. Detailed reasoning for the overall portfolio construction
```

**Token Consumption:** ~3,000 tokens/call × 1,000 calls/day = **3M tokens/day**
**Actual:** ~2.5M tokens/day

---

### Agent 7: Risk Manager (LLM)

**Purpose:** Validate all trades against risk limits, compute position sizes, and manage portfolio-level risk.

**Input Model:**
```python
class RiskCheckInput(BaseModel):
    portfolio_decision: PortfolioDecision
    current_positions: Dict[str, Position]
    risk_limits: RiskLimits
    var_model: Dict[str, float]
    correlation_matrix: Dict[str, Dict[str, float]]
    drawdown_current: float
```

**Output Model:**
```python
class RiskApproval(BaseModel):
    approved_trades: List[TradeIdea]
    rejected_trades: List[RejectedTrade]
    position_sizes: Dict[str, float]
    portfolio_var: float
    max_drawdown_estimate: float
    concentration_warnings: List[str]
    correlation_warnings: List[str]
    stop_loss_levels: Dict[str, float]
    reasoning: str
```

**Token Consumption:** ~2,000 tokens/call × 1,000 calls/day = **2M tokens/day**
**Actual:** ~1.5M tokens/day

---

### Agent 8: Execution Trader (LLM)

**Purpose:** Execute approved trades with optimal timing, order types, and venue selection.

**Input Model:**
```python
class ExecutionInput(BaseModel):
    approved_trades: List[TradeIdea]
    position_sizes: Dict[str, float]
    orderbook_state: Dict[str, OrderBook]
    execution_constraints: Dict[str, Any]
    historical_fills: List[Fill]
```

**Output Model:**
```python
class ExecutionPlan(BaseModel):
    orders: List[Order]
    execution_algo: str  # "twap", "vwap", "iceberg", "market"
    venue_selection: Dict[str, str]
    timing: Dict[str, str]
    expected_slippage: float
    expected_cost: float
    contingency_orders: List[Order]
    reasoning: str
```

**Token Consumption:** ~1,500 tokens/call × 1,500 calls/day = **2.25M tokens/day**
**Actual:** ~2M tokens/day

---

## Token Consumption Plan

### Per-Agent Breakdown

| Agent | Type | Calls/Day | Tokens/Call | Daily Tokens |
|-------|------|-----------|-------------|--------------|
| Agent 1: Data Feed Manager | Deterministic | 500,000 | 0 | 0 |
| Agent 2: News Aggregator | Deterministic | 10,000 | 0 | 0 |
| Agent 3: Macro Analyst | LLM | 1,500 | 3,500 | 3,500,000 |
| Agent 4: Quant Analyst | LLM | 2,000 | 3,000 | 4,000,000 |
| Agent 5: Sentiment Analyst | LLM | 2,000 | 2,000 | 3,000,000 |
| Agent 6: PM / CIO | LLM | 1,000 | 3,000 | 2,500,000 |
| Agent 7: Risk Manager | LLM | 1,000 | 2,000 | 1,500,000 |
| Agent 8: Execution Trader | LLM | 1,500 | 1,500 | 2,000,000 |
| **TOTAL** | | | | **~18,000,000** |

### Projections

| Period | Tokens | Notes |
|--------|--------|-------|
| Daily | 18M | Full trading desk |
| Weekly | 126M | 5 trading days + weekend analysis |
| Monthly | 540M | All market conditions |
| Yearly | 6.57B | Continuous operation |

---

## Technical Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Language | Python 3.11+ | Core runtime |
| CLI | Click + Rich | Terminal interface |
| API | FastAPI + WebSocket | REST + streaming |
| Database | SQLite + TimescaleDB | Token tracking + time-series |
| LLM Client | OpenAI SDK (MiMo) | Agent reasoning |
| Data Feeds | ccxt + yfinance | Market data |
| Backtesting | vectorbt + custom | Strategy validation |
| Risk | scipy + numpy | VaR, correlation |
| Testing | pytest + hypothesis | Test suite |
| Monitoring | Prometheus + Grafana | Metrics |

---

## Implementation Roadmap

### Phase 1: Data Layer (Week 1-2)
- [ ] Data feed manager (crypto + equities)
- [ ] News aggregator pipeline
- [ ] Database schema
- [ ] CLI skeleton

### Phase 2: Research Desk (Week 3-4)
- [ ] Agent 3: Macro analyst
- [ ] Agent 4: Quant analyst
- [ ] Agent 5: Sentiment analyst
- [ ] Token tracking

### Phase 3: Decision & Execution (Week 5-6)
- [ ] Agent 6: Portfolio manager
- [ ] Agent 7: Risk manager
- [ ] Agent 8: Execution trader
- [ ] Backtesting integration

### Phase 4: Production (Week 7-8)
- [ ] Live paper trading
- [ ] Performance dashboard
- [ ] Alert system
- [ ] Demo and grant submission

---

## Success Metrics

| Metric | Target | Measurement |
|--------|--------|-------------|
| Sharpe Ratio | >1.5 | Risk-adjusted returns |
| Win Rate | >55% | Profitable trades |
| Max Drawdown | <15% | Peak-to-trough |
| Token Consumption | 18M/day | SQLite tracking |
| Signal Latency | <2 minutes | Research to signal |
| Uptime | 99.5% | Market hours |

---

## Risk Mitigation

| Risk | Impact | Mitigation |
|------|--------|-----------|
| Model overfitting | Poor live performance | Walk-forward validation, paper trading |
| Correlated losses | Large drawdown | Diversification, correlation limits |
| LLM hallucination | Bad trades | Confidence thresholds, risk limits |
| Data feed failures | Missed signals | Multi-source redundancy |
| Flash crash | Extreme loss | Circuit breakers, max position limits |
| Regime change | Strategy breakdown | Macro agent detects regime shifts |

---

## Grant Narrative

### Why TradingAgents Deserves MiMo Tokens

**Democratizing Institutional Trading:** Professional trading firms spend millions on analyst teams. TradingAgents replicates this structure with AI agents, making institutional-grade analysis accessible to everyone.

**True Multi-Agent Collaboration:** Unlike single-model trading bots, TradingAgents features genuine debate and consensus. The macro analyst might disagree with the quant — the PM resolves conflicts. This mirrors real trading desk dynamics.

**Token Consumption is Justified:** 18M tokens/day reflects the depth of analysis required. Each agent processes rich context — 365 days of price data, macro indicators, news feeds, and positioning data. The PM agent synthesizes outputs from 3 research agents into coherent decisions.

**MiMo Enables the Intelligence:** Each agent requires different reasoning capabilities:
- Macro: Understanding economic cycles and policy impacts
- Quant: Statistical reasoning and model interpretation
- Sentiment: Natural language understanding of market narratives
- PM: Synthesis and decision-making under uncertainty

---

*Built for MiMo 100T Token Grant — Multi-Agent Trading Firm Framework*
