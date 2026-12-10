"""
Time Series Forecasting App with Streamlit
Supports StatsForecast, MLForecast, and NeuralForecast modules
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import json

# Add the full_pipeline directory to path to import forecasting modules
pipeline_path = Path(__file__).parent / 'full_pipeline'
sys.path.insert(0, str(pipeline_path))

# Import forecasting modules
try:
    from df_statsforecast import StatsforecastForecaster, train_test_split_ts
    STATSFORECAST_AVAILABLE = True
except ImportError as e:
    STATSFORECAST_AVAILABLE = False
    st.error(f"StatsForecast module not available: {e}")

try:
    from df_mlforecast import MLForecastForecaster
    MLFORECAST_AVAILABLE = True
except ImportError as e:
    MLFORECAST_AVAILABLE = False
    st.error(f"MLForecast module not available: {e}")

try:
    from df_neuralforecast import NeuralForecastForecaster
    NEURALFORECAST_AVAILABLE = True
except ImportError as e:
    NEURALFORECAST_AVAILABLE = False
    st.error(f"NeuralForecast module not available: {e}")

# Import sample data
try:
    from sample_data import DATASETS, get_sample_data
    SAMPLE_DATA_AVAILABLE = True
except ImportError:
    SAMPLE_DATA_AVAILABLE = False
    st.warning("Sample data module not available. Only file upload will work.")


# Page configuration
st.set_page_config(
    page_title="Backpack to the Future",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Model configurations
STATSFORECAST_MODELS = [
    'arima', 'auto_arima', 'auto_ets', 'naive',
    'seasonal_naive', 'random_walk_with_drift', 'window_average', 'seasonal_window_average'
]

MLFORECAST_MODELS = [
    'xgboost', 'lightgbm', 'random_forest', 'catboost', 'linear'
]

NEURALFORECAST_MODELS = [
    'mlp', 'rnn', 'lstm', 'gru'
]

FAMILY_COLORS = {"StatsForecast": "#2E4A7D", "MLForecast": "#A63D40", "NeuralForecast": "#D08C2E"}

MODEL_BLURBS = {
    "naive": "Tomorrow = today. The baseline every model must beat.",
    "seasonal_naive": "Repeats last season. Great baseline for strongly seasonal data.",
    "random_walk_with_drift": "Naive plus the average trend.",
    "window_average": "Average of the last few points. Smooths noise.",
    "seasonal_window_average": "Average of the same season in past cycles.",
    "arima": "Models trend and autocorrelation with fixed settings.",
    "auto_arima": "ARIMA that searches for its own best settings.",
    "auto_ets": "Exponential smoothing: weighs recent data more, handles trend and season.",
    "xgboost": "Gradient-boosted trees on lag features. Strong and fast.",
    "lightgbm": "Like XGBoost, but faster on large data.",
    "random_forest": "Many decision trees averaged. Robust, rarely extrapolates trends.",
    "catboost": "Boosted trees that are good with little tuning.",
    "linear": "Straight-line regression on lags. Simple and explainable.",
    "mlp": "Basic neural net over a window of past values.",
    "rnn": "Neural net that reads the series step by step, with memory.",
    "lstm": "RNN with long-term memory gates. Good for long patterns.",
    "gru": "Lighter LSTM. Similar accuracy, trains faster.",
}

RECURRENT_MODELS = ['rnn', 'lstm', 'gru']

# Frequency options
FREQUENCY_OPTIONS = {
    'Hourly': 'H',
    'Daily': 'D',
    'Weekly': 'W',
    'Monthly (Start)': 'MS',
    'Monthly (End)': 'M',
    'Quarterly (Start)': 'QS',
    'Quarterly (End)': 'Q',
    'Yearly (Start)': 'YS',
    'Yearly (End)': 'Y'
}


def initialize_session_state():
    """Initialize session state variables"""
    if 'forecast_results' not in st.session_state:
        st.session_state.forecast_results = None
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'current_data' not in st.session_state:
        st.session_state.current_data = None


def load_uploaded_file(uploaded_file) -> Optional[pd.DataFrame]:
    """Load a CSV with friendly errors for common problems."""
    try:
        df = pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        st.error("❌ The file is empty.")
        return None
    except pd.errors.ParserError:
        st.error("❌ Couldn't parse this CSV. Check that it is comma-separated and every row has the same number of columns.")
        return None
    except UnicodeDecodeError:
        st.error("❌ Couldn't read the file's text encoding. Re-save it as UTF-8 CSV.")
        return None
    except Exception as e:
        st.error(f"❌ Couldn't load the file: {e}")
        return None

    if df.shape[1] < 2:
        st.error("❌ Need at least 2 columns: a date column and a value column.")
        return None
    return df


def validate_and_prepare_data(df: pd.DataFrame, date_col: str, value_col: str) -> Optional[pd.DataFrame]:
    """Validate the chosen columns and return a clean ds/y frame."""
    if date_col == value_col:
        st.error("❌ Date and value columns must be different.")
        return None

    # --- Date column ---
    dates = pd.to_datetime(df[date_col], errors='coerce')
    bad_dates = dates.isna().sum()
    if bad_dates == len(df):
        st.error(f"❌ '{date_col}' doesn't contain dates. Pick the column that holds your dates.")
        return None
    if bad_dates > 0:
        st.warning(f"⚠️ {bad_dates} rows in '{date_col}' aren't valid dates and were dropped.")

    # --- Value column ---
    values = pd.to_numeric(df[value_col], errors='coerce')
    bad_vals = values.isna().sum() - df[value_col].isna().sum()   # text that wasn't a number
    if values.notna().sum() == 0:
        st.error(f"❌ '{value_col}' has no numeric values. Pick a numeric column to forecast.")
        return None
    if bad_vals > 0:
        st.warning(f"⚠️ {bad_vals} non-numeric values in '{value_col}' were dropped.")

    prepared = pd.DataFrame({'ds': dates, 'y': values}).dropna()

    # --- Duplicates & order ---
    dupes = prepared['ds'].duplicated().sum()
    if dupes > 0:
        st.warning(f"⚠️ {dupes} duplicate dates found; kept the average value for each date.")
        prepared = prepared.groupby('ds', as_index=False)['y'].mean()

    return prepared.sort_values('ds').reset_index(drop=True)


def plot_time_series(df: pd.DataFrame, title: str = "Time Series Data"):
    """Plot time series using Plotly"""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df['ds'],
        y=df['y'],
        mode='lines',
        name='Actual',
        line=dict(color='#1f77b4', width=2)
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode='x unified',
        template='plotly_white',
        height=400
    )

    return fig


def plot_forecast_results(results: Dict[str, Any], title: str = "Forecast Results"):
    """Plot forecast vs actual values"""
    forecasts_df = results['forecasts'].copy()

    fig = go.Figure()

    # Only plot if we have actual values (not NaN)
    if 'y_true' in forecasts_df.columns and not forecasts_df['y_true'].isna().all():
        # Plot actual values
        fig.add_trace(go.Scatter(
            x=forecasts_df['ds'],
            y=forecasts_df['y_true'],
            mode='lines+markers',
            name='Actual',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=6)
        ))

    # Plot predictions
    fig.add_trace(go.Scatter(
        x=forecasts_df['ds'],
        y=forecasts_df['y_pred'],
        mode='lines+markers',
        name='Forecast',
        line=dict(color='#ff7f0e', width=2, dash='dash'),
        marker=dict(size=6, symbol='diamond')
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode='x unified',
        template='plotly_white',
        height=500,
        showlegend=True
    )

    return fig

def plot_model_comparison(all_results: Dict[str, Dict[str, Any]], title: str = "Model Comparison"): # run multiple models at once and compare the forecasts
    """Actual line + one forecast line per model"""
    fig = go.Figure()
    first = next(iter(all_results.values()))['forecasts']
    if 'y_true' in first.columns and not first['y_true'].isna().all():
        fig.add_trace(go.Scatter(x=first['ds'], y=first['y_true'], mode='lines+markers',
                                 name='Actual', line=dict(color='black', width=2)))
    for model, res in all_results.items():
        f = res['forecasts']
        fig.add_trace(go.Scatter(x=f['ds'], y=f['y_pred'], mode='lines',
                                 name=model, line=dict(dash='dash')))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Value",
                      hovermode='x unified', template='plotly_white', height=500)
    return fig

def plot_top_models_cv(all_results: Dict[str, Dict[str, Any]], data: pd.DataFrame,
                       top_models: list, title: str = "Top Models: Back-test Forecasts"):
    """Full actual series + each top model's back-test predictions, with window cutoffs marked."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data['ds'], y=data['y'], mode='lines',
                             name='Actual', line=dict(color='black', width=2)))

    for rank, model in enumerate(top_models, start=1):
        cv = all_results[model]['cv_df']
        for i, (cutoff, g) in enumerate(cv.groupby('cutoff')):
            fig.add_trace(go.Scatter(
                x=g['ds'], y=g['y_pred'], mode='lines',
                name=f"#{rank} {model}", legendgroup=model,
                showlegend=(i == 0),                    # one legend entry per model
                line=dict(dash='dash', width=2)
            ))

    # Vertical line at each window's cutoff
    first_cv = all_results[top_models[0]]['cv_df']
    for cutoff in first_cv['cutoff'].unique():
        fig.add_vline(x=pd.Timestamp(cutoff), line=dict(color='gray', dash='dot', width=1))

    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Value",
                      hovermode='x unified', template='plotly_white', height=500)
    return fig

def display_metrics(metrics: Dict[str, float]):
    """Display metrics in columns"""
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="MAE (Mean Absolute Error)",
            value=f"{metrics['mae']:.4f}",
            help="Average absolute difference between predicted and actual values"
        )

    with col2:
        st.metric(
            label="RMSE (Root Mean Squared Error)",
            value=f"{metrics['rmse']:.4f}",
            help="Square root of average squared differences (penalizes larger errors)"
        )

    with col3:
        st.metric(
            label="MAPE (Mean Absolute % Error)",
            value=f"{metrics['mape']:.2f}%",
            help="Average percentage error (scale-independent metric)"
        )


def fix_forecast_actuals(results: Dict[str, Any], test_df: pd.DataFrame, horizon: int) -> Dict[str, Any]:
    """
    Fix actual values in forecast results by properly aligning with test data.
    This completely rebuilds the forecasts DataFrame to ensure correct alignment.
    """
    if results is None or test_df is None:
        return results

    forecasts_df = results['forecasts'].copy()

    # Get the first 'horizon' rows from test data
    test_subset = test_df.head(horizon).reset_index(drop=True)

    # Determine how many values we can match
    n_match = min(len(forecasts_df), len(test_subset))

    # Create a new dataframe with correct alignment
    new_forecasts = pd.DataFrame({
        'ds': test_subset['ds'].iloc[:n_match].values,
        'y_true': test_subset['y'].iloc[:n_match].values,
        'y_pred': forecasts_df['y_pred'].iloc[:n_match].values
    })

    # Add unique_id if it exists
    if 'unique_id' in forecasts_df.columns:
        new_forecasts['unique_id'] = forecasts_df['unique_id'].iloc[:n_match].values

    # Recalculate metrics with correct alignment
    actuals = new_forecasts['y_true'].values
    predictions = new_forecasts['y_pred'].values

    errors = actuals - predictions
    metrics = {
        'mae': float(np.mean(np.abs(errors))),
        'rmse': float(np.sqrt(np.mean(errors ** 2))),
        'mape': float(np.mean(np.abs(errors / actuals)) * 100) if np.all(actuals != 0) else np.nan
    }

    return {
        'forecasts': new_forecasts,
        'metrics': metrics
    }

def compute_cv_metrics(cv: pd.DataFrame, data: pd.DataFrame, season_length: int) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Per-window MAE/RMSE/MAPE/sMAPE/MASE, plus their average across windows."""
    rows = []
    for cutoff, g in cv.groupby('cutoff'):
        y, yhat = g['y_true'].values, g['y_pred'].values
        e = y - yhat

        # MASE scale: in-sample seasonal-naive MAE on history up to this cutoff
        hist = data.loc[pd.to_datetime(data['ds']) <= cutoff, 'y'].values
        m = season_length if len(hist) > season_length else 1
        scale = np.mean(np.abs(hist[m:] - hist[:-m]))

        rows.append({
            'cutoff': cutoff,
            'mae': np.mean(np.abs(e)),
            'rmse': np.sqrt(np.mean(e ** 2)),
            'mape': np.mean(np.abs(e / y)) * 100,
            'smape': np.mean(2 * np.abs(e) / (np.abs(y) + np.abs(yhat))) * 100,
            'mase': np.mean(np.abs(e)) / scale if scale > 0 else np.nan,
        })
    per_window = pd.DataFrame(rows)
    return per_window, per_window.drop(columns='cutoff').mean().to_dict()

def run_backtest(module_type: str, model_type: str, data: pd.DataFrame, 
                 params: Dict[str, Any], n_windows: int, step_size: int) -> Optional[Dict[str, Any]]:
    """Rolling-origin cross-validation for one model."""
    try:
        if module_type == "StatsForecast":
            f = StatsforecastForecaster(model_type=model_type, freq=params['freq'],
                                        season_length=params['season_length'],
                                        **params.get('model_params', {}))
        elif module_type == "MLForecast":
            f = MLForecastForecaster(model_type=model_type, freq=params['freq'],
                                     lags=params.get('lags'), **params.get('model_params', {}))
        else:
            f = NeuralForecastForecaster(model_type=model_type, freq=params['freq'],
                                         input_size=params.get('input_size', 12),
                                         horizon=params['horizon'], **params.get('model_params', {}))
            res = f.cross_validation(data, horizon=params['horizon'],
                                 n_windows=n_windows, step_size=step_size)
            res['per_window'], res['metrics'] = compute_cv_metrics(
                res['cv_df'], data, params['season_length'])
            return res
    except Exception as e:
        st.error(f"Back-test failed for {model_type}: {e}")
        return None

def run_forecast(
    module_type: str,
    model_type: str,
    strategy: str,
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame],
    params: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Run forecasting based on selected module and strategy"""

    try:
        # Create forecaster based on module type
        if module_type == "StatsForecast":
            if not STATSFORECAST_AVAILABLE:
                st.error("StatsForecast module is not available")
                return None

            forecaster = StatsforecastForecaster(
                model_type=model_type,
                freq=params['freq'],
                season_length=params['season_length'],
                **params.get('model_params', {})
            )

        elif module_type == "MLForecast":
            if not MLFORECAST_AVAILABLE:
                st.error("MLForecast module is not available")
                return None

            forecaster = MLForecastForecaster(
                model_type=model_type,
                freq=params['freq'],
                lags=params.get('lags'),
                **params.get('model_params', {})
            )

        elif module_type == "NeuralForecast":
            if not NEURALFORECAST_AVAILABLE:
                st.error("NeuralForecast module is not available")
                return None

            forecaster = NeuralForecastForecaster(
                model_type=model_type,
                freq=params['freq'],
                input_size=params.get('input_size', 12),
                horizon=params['horizon'],
                **params.get('model_params', {})
            )

        else:
            st.error(f"Unknown module type: {module_type}")
            return None

        # Run forecast based on strategy
        # Note: Data is already in standard format with columns 'ds' and 'y'
        if strategy == "One-step forecast":
            if test_df is None:
                st.error("Test data is required for one-step forecasting")
                return None
            results = forecaster.one_step_forecast(
                train_df,
                test_df,
                target_col='y',
                date_col='ds',
                unique_id='1'
            )

        elif strategy == "Multi-step recursive":
            if module_type == "NeuralForecast" and model_type in RECURRENT_MODELS:
                results = forecaster.multi_step_forecast(
                    train_df,
                    params['horizon'],
                    target_col='y',
                    date_col='ds',
                    unique_id='1',
                    test_df=test_df,
                    use_recurrent=True
                )
            else:
                results = forecaster.multi_step_forecast(
                    train_df,
                    params['horizon'],
                    target_col='y',
                    date_col='ds',
                    unique_id='1',
                    test_df=test_df
                )

        elif strategy == "Multi-output direct":
            # Check if multi-output is supported
            if module_type == "StatsForecast":
                st.error("❌ Multi-output forecasting is not supported for StatsForecast models. "
                        "Statistical models (ARIMA/ETS) can only do recursive forecasting. "
                        "Please select 'Multi-step recursive' or use ML/Neural models.")
                return None

            results = forecaster.multi_output_forecast(
                train_df,
                params['horizon'],
                target_col='y',
                date_col='ds',
                unique_id='1',
                test_df=test_df
            )

        else:
            st.error(f"Unknown strategy: {strategy}")
            return None

        # Fix actual values alignment for multi-step and multi-output strategies
        if strategy in ["Multi-step recursive", "Multi-output direct"] and test_df is not None:
            results = fix_forecast_actuals(results, test_df, params['horizon'])

        return results

    except NotImplementedError as e:
        st.error(f"❌ {str(e)}")
        return None
    except Exception as e:
        st.error(f"Error during forecasting: {e}")
        st.exception(e)
        return None

FAMILY_INFO = {
    "StatsForecast": {
        "title": "Statistical models", "color": "#2E4A7D",
        "best": """**Start here. Almost always.**
- Small data (dozens to a few hundred points) is fine.
- Clear trend and/or seasonality? ETS and ARIMA are built for exactly that.
- Fast, explainable, and they give you a solid baseline.

*Rule of thumb:* if a fancy model can't beat `auto_ets` or `seasonal_naive`, you don't need the fancy model.""",
        "knobs": """- **Season length:** 12 for monthly, 7 for daily-with-weekly-pattern, 52 for weekly. *Adjust when* the season looks wrong in the plot.
- **Model choice:** `auto_ets` / `auto_arima` pick their own settings. *Use plain `arima`* only when you know the orders you want.
- **Horizon:** keep it to about 1–2 seasons. *Shorten it* if errors explode far out.
- **Strategy:** recursive only; stats models can't do direct multi-output.""",
        "code": """from statsforecast import StatsForecast
from statsforecast.models import AutoETS, SeasonalNaive

sf = StatsForecast(models=[AutoETS(season_length=12), SeasonalNaive(season_length=12)], freq="MS")
sf.fit(train_df)                  # columns: unique_id, ds, y
forecast = sf.predict(h=12)""",
    },
    "MLForecast": {
        "title": "Machine learning models", "color": "#A63D40",
        "best": """**Reach for these when:**
- You have more data (hundreds+ points) or many related series.
- Patterns are non-linear or depend on extra features (holidays, price, weather).
- Stats models plateau and you want to squeeze out more accuracy.

*Rule of thumb:* trees can't extrapolate a trend on their own. If your data trends upward, add a differencing transform or expect them to flatten out.""",
        "knobs": """- **Lags:** which past values become features. Always include `1` and one full season (e.g. `12`). *Add more* if the pattern has longer memory.
- **Model:** `lightgbm` is the go-to default; `linear` is a great sanity check.
- **Strategy:** recursive (one model, feeds itself) vs direct (one model per step). *Try direct* if recursive errors snowball.
- **n_estimators / max_depth:** *raise* for complex data, *lower* if it overfits (great train, bad test).""",
        "code": """from mlforecast import MLForecast
from lightgbm import LGBMRegressor

mlf = MLForecast(models=[LGBMRegressor()], freq="MS", lags=[1, 12])
mlf.fit(train_df)                 # columns: unique_id, ds, y
forecast = mlf.predict(h=12)""",
    },
    "NeuralForecast": {
        "title": "Neural network models", "color": "#D08C2E",
        "best": """**Rarely the first choice, sometimes the best last one:**
- Lots of data (thousands of points, or many series).
- Long, complex patterns that simpler models miss.
- You have time to train and tune (they're the slowest here).

*Rule of thumb:* on small datasets like AirPassengers, a neural net usually loses to ETS. That's a lesson, not a bug.""",
        "knobs": """- **Input size:** how many past points the network sees. Start at 2× the season. *Raise* for long patterns.
- **Max steps:** training length. *Raise* if the forecast looks flat or lazy, *lower* if it's slow or overfits.
- **Hidden size:** network capacity. Bigger isn't better on small data.
- **Model:** `mlp` is fastest; `lstm` / `gru` remember longer sequences.""",
        "code": """from neuralforecast import NeuralForecast
from neuralforecast.models import LSTM

nf = NeuralForecast(models=[LSTM(h=12, input_size=24, max_steps=200)], freq="MS")
nf.fit(train_df)                  # columns: unique_id, ds, y
forecast = nf.predict()""",
    },
}


def render_family_tab(family: str):
    """Draw the explainer boxes; return an empty slot for the chart (filled later)."""
    info = FAMILY_INFO[family]
    st.markdown(f"<h2 style='color:{info['color']}'>{info['title']}</h2>", unsafe_allow_html=True)
    slot = st.container()
    with st.expander("When is this the best first choice, and why?"):
        st.markdown(info["best"])
    with st.expander("Things you can adjust, and when to adjust them"):
        st.markdown(info["knobs"])
    with st.expander("Show me the code"):
        st.code(info["code"], language="python")
    return slot


def fill_family_chart(slot, family, all_results, train_df, season_length):
    """Forecast vs actual vs seasonal-naive benchmark for this family's models."""
    with slot:
        mine = {k: v for k, v in (all_results or {}).items() if k.startswith(family)}
        if not mine:
            st.info("Pick a model from this family in Model Summaries and hit Launch to see it here.")
            return
        first = next(iter(mine.values()))
        if "cv_df" in first:
            st.caption("Back-test mode: showing each window's forecasts.")
            st.plotly_chart(plot_top_models_cv(mine, st.session_state.current_data, list(mine)), width="stretch")
            return
        fc = first["forecasts"]
        m = int(season_length)
        last_season = train_df["y"].values[-m:]
        naive = [last_season[i % m] for i in range(len(fc))]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fc["ds"], y=fc["y_true"], name="Actual",
                                 line=dict(color="#1F2A44", width=3)))
        fig.add_trace(go.Scatter(x=fc["ds"], y=naive, name="Seasonal naive (benchmark)",
                                 line=dict(color="gray", dash="dot")))
        for label, res in mine.items():
            fig.add_trace(go.Scatter(x=res["forecasts"]["ds"], y=res["forecasts"]["y_pred"],
                                     name=label.split(": ")[1],
                                     line=dict(color=FAMILY_INFO[family]["color"], dash="dash")))
        fig.update_layout(template="plotly_white", height=450, hovermode="x unified",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
        st.caption("If the dashed line isn't closer to Actual than the dotted benchmark, "
                   "the model isn't earning its complexity.")

def main():
    """Main Streamlit app"""
    initialize_session_state()

    # Header
    css = Path(__file__).with_name("style.css").read_text()
    st.markdown(f"<{'style'}>{css}</{'style'}>", unsafe_allow_html=True)
    t1, t2 = st.columns([10, 1], vertical_alignment="center")
    with t1:
        st.title("Backpack to the Future")
        st.caption("A field guide to forecasting: pick a dataset, pick some models, hit launch.")
    with t2:
        cfg_box = st.popover("", icon=":material/save:", help="Save or load your settings")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Model Summaries", "StatsForecast", "Machine Learning", "Neural Networks", "Decision Map"]
    )

    with tab2:
        slot_stats = render_family_tab("StatsForecast")
    with tab3:
        slot_ml = render_family_tab("MLForecast")
    with tab4:
        slot_nn = render_family_tab("NeuralForecast")
    with tab5:
        with st.expander("Not sure where to start? Follow the map", expanded=False):
            st.graphviz_chart("""
            digraph {
              rankdir=TB; bgcolor="transparent";
              node [shape=box, style="rounded,filled", fontname="Courier", fontsize=11,
                    color="#1F2A44", fillcolor="#E6D5B8", fontcolor="#1F2A44"];
              edge [color="#1F2A44", fontname="Courier", fontsize=10];

              start [label="START\\nLook at your plot", fillcolor="#C8553D", fontcolor="#F4EBDD"];
              base  [label="Always run a baseline\\nseasonal_naive"];
              size  [label="How much data?", shape=diamond, fillcolor="#F4EBDD"];
              small [label="Under ~300 points\\nauto_ets / auto_arima", fillcolor="#2E4A7D", fontcolor="#F4EBDD"];
              big   [label="Hundreds+ points or extra features\\nlightgbm / xgboost (lags 1 + season)", fillcolor="#A63D40", fontcolor="#F4EBDD"];
              huge  [label="Thousands of points, long complex patterns\\nmlp, then lstm / gru", fillcolor="#D08C2E", fontcolor="#1F2A44"];
              beat  [label="Did it beat the baseline?", shape=diamond, fillcolor="#F4EBDD"];
              yes   [label="Back-test it (3 windows)\\nand trust the leaderboard"];
              no    [label="Simpler is fine.\\nKeep the baseline or ETS"];

              start -> base -> size;
              size -> small [label=" small"];
              size -> big   [label=" medium"];
              size -> huge  [label=" large"];
              small -> beat; big -> beat; huge -> beat;
              beat -> yes [label=" yes"];
              beat -> no  [label=" no"];
            }
            """)
            st.caption("Loose rules, not laws. When in doubt: baseline first, simplest model that wins.")

    with tab1:

        # ---- Save / Load configuration ----
        with cfg_box:            
            cfg_file = st.file_uploader("Load config (.json)", type="json", key="cfg_upload")
            if cfg_file is not None and st.session_state.get("cfg_loaded_id") != cfg_file.file_id:
                loaded = json.load(cfg_file)
                for k, v in loaded.items():
                    if k.startswith("cfg_"):
                        st.session_state[k] = v
                st.session_state["cfg_loaded_id"] = cfg_file.file_id   # apply each file once
                st.rerun()

            current = {k: v for k, v in st.session_state.items()
                        if k.startswith("cfg_") and k not in ("cfg_upload", "cfg_loaded_id")}
            st.download_button("Download current config", data=json.dumps(current, indent=2),
                                file_name="forecast_config.json", mime="application/json")

        st.subheader("Step 1. Pick your data")
        UPLOAD = "Upload my own"
        DATASET_ICONS = {
            UPLOAD: ":material/upload_file:",
            "AirPassengers (Monthly, 1949-1960)": ":material/flight:",
            "Energy Consumption (Daily, 2023)": ":material/bolt:",
            "Retail Sales (Weekly, 2021-2023)": ":material/shopping_cart:",
            "Temperature (Daily, 2022-2023)": ":material/thermostat:",
        }
        data, metadata = None, {}

        c1, c2 = st.columns([5, 1])
        with c1:
            choice = st.selectbox("Dataset", [UPLOAD] + list(DATASETS.keys()), index=1)
        with c2:
            st.markdown(f"## {DATASET_ICONS.get(choice, ':material/insights:')}")

        if choice == UPLOAD:
            st.caption("Your CSV needs a header row, one **date** column (like 2024-01-31) and one "
                       "**numeric** column to forecast. One row per time period, at least ~30 rows.")
            uploaded_file = st.file_uploader("Drop a CSV here", type=["csv"])
            if uploaded_file is None:
                st.info("Waiting for a CSV file.")
                st.stop()
            raw = load_uploaded_file(uploaded_file)
            if raw is None:
                st.stop()
            cc1, cc2 = st.columns(2)
            date_col = cc1.selectbox("Date column", raw.columns)
            value_col = cc2.selectbox("Value column", raw.columns, index=min(1, len(raw.columns) - 1))
            data = validate_and_prepare_data(raw, date_col, value_col)
            if data is None:
                st.stop()
        else:
            data, metadata = get_sample_data(choice)
            st.caption(metadata["description"])

        st.session_state.current_data = data
        st.session_state.data_loaded = True
        st.plotly_chart(plot_time_series(data, title="Your data, before any forecasting"), width="stretch")

        st.caption(f"{len(data)} observations  |  mean {data['y'].mean():.1f}  |  "
                   f"range {data['y'].min():.1f} to {data['y'].max():.1f}")
        with st.expander("Peek at the raw data"):
            st.dataframe(data, height=250)
        # Only show configuration if data is loaded
        if st.session_state.data_loaded and st.session_state.current_data is not None:
            data = st.session_state.current_data

        st.subheader("Step 2. Pick your models (up to 2 of each)")
        m1, m2, m3 = st.columns(3)
        stats_picks = m1.multiselect("Statistical", STATSFORECAST_MODELS, default=["auto_ets"],
                                     max_selections=2, key="cfg_models_stats")
        ml_picks = m2.multiselect("Machine Learning", MLFORECAST_MODELS, default=["lightgbm"],
                                  max_selections=2, key="cfg_models_ml")
        nn_picks = m3.multiselect("Neural Network", NEURALFORECAST_MODELS, default=[],
                                  max_selections=2, key="cfg_models_neural")

        selections = ([("StatsForecast", m) for m in stats_picks] +
                      [("MLForecast", m) for m in ml_picks] +
                      [("NeuralForecast", m) for m in nn_picks])
        if not selections:
            st.info("Pick at least one model to continue.")
            st.stop()

        # Strategy Selection
        st.subheader("Step 3. Fine-tune (defaults are a safe start)")            
        strategy = st.radio(
                "Select strategy:",
                ["One-step forecast", "Multi-step recursive", "Multi-output direct"],
                help="One-step=iterative (slowest, most accurate), Recursive=default, Direct=all at once",
                key="cfg_strategy"  # NEW
        )

        # Show warning for StatsForecast + Multi-output
        if stats_picks and strategy == "Multi-output direct":
            st.warning("⚠️ Multi-output is NOT supported for StatsForecast models")


        # Train/Test Split
        test_size = st.slider(
            "Test set size (%)",
            min_value=5, max_value=50, value=20, step=5,
            help="Percentage of data to use for testing",
            key="cfg_test_size"  # NEW
        )

        MIN_ROWS = 10
        if len(data) < MIN_ROWS:
            st.error(f"❌ Only {len(data)} usable rows. Need at least {MIN_ROWS} to train and test a model.")
            st.stop()

        test_size_n = int(len(data) * test_size / 100)
        train_df, test_df = train_test_split_ts(data, test_size=test_size_n)

        fmt = lambda d: pd.Timestamp(d).strftime("%b %d %Y").upper()
        st.markdown(f"""
        <div class="tc-wrap">
          <div class="tc red"><div class="lbl">HISTORY STARTS</div><div class="val">{fmt(train_df['ds'].min())}</div></div>
          <div class="tc green"><div class="lbl">PRESENT TIME (CUTOFF)</div><div class="val">{fmt(train_df['ds'].max())}</div></div>
          <div class="tc amber"><div class="lbl">FORECAST UNTIL</div><div class="val">{fmt(test_df['ds'].max())}</div></div>
        </div>""", unsafe_allow_html=True)

        if len(test_df) < 1:
            st.error("❌ Test set is empty. Increase the test size % or use more data.")
            st.stop()

        st.info(f"Train: {len(train_df)} | Test: {len(test_df)}")

        # Detect the time step from the dates themselves
        detected = pd.infer_freq(data["ds"].sort_values()) or metadata.get("freq", "MS")
        labels = list(FREQUENCY_OPTIONS.keys())
        codes = list(FREQUENCY_OPTIONS.values())
        match = next((l for l, c in zip(labels, codes) if detected.startswith(c)), labels[3])

        # When the dataset changes, reset the dropdown to the detected step
        if st.session_state.get("last_dataset") != choice:
            st.session_state["cfg_freq"] = match
            st.session_state["last_dataset"] = choice

        freq_label = st.selectbox("Time step", labels, key="cfg_freq",
                                  help=f"Detected from your dates: {match}")
        freq = FREQUENCY_OPTIONS[freq_label]


        # Season length
        if metadata and 'season_length' in metadata:
            default_season = metadata['season_length']
        else:
            default_season = 12

        season_length = st.number_input(
            "Season length:",
            min_value=1,
            max_value=365,
            value=default_season,
            help="Number of periods in a season (e.g., 12 for monthly data with yearly seasonality)",
            key="cfg_season"  # NEW
        )

        # Forecast horizon
        if metadata and 'recommended_horizon' in metadata:
            default_horizon = metadata['recommended_horizon']
        else:
            default_horizon = min(12, len(test_df))

        horizon = st.number_input(
            "Forecast horizon (h):",
            min_value=1,
            max_value=len(test_df),
            value=default_horizon,
            help="Number of periods to forecast ahead",
            key="cfg_horizon"  # NEW
        )

        # Module-specific parameters
        model_params = {}

        if ml_picks:
            with st.expander("ML-Specific Parameters"):
                lags_input = st.text_input(
                    "Lags (comma-separated):",
                    value="1,12",
                    help="Lag features to use (e.g., 1,12 for lag-1 and lag-12)",
                    key="cfg_lags"  # NEW
                )
                try:
                    lags = [int(x.strip()) for x in lags_input.split(',')]
                except:
                    lags = [1, 12]

        if nn_picks:
            with st.expander("Neural-Specific Parameters"):
                input_size = st.number_input(
                    "Input size (lookback window):",
                    min_value=1, max_value=min(100, len(train_df)), value=min(12, len(train_df) // 2),
                    help="Number of past observations to use",
                    key="cfg_input_size"  # NEW
                )

                hidden_size = st.number_input(
                    "Hidden size:",
                    min_value=4, max_value=128, value=16,
                    help="Size of hidden layers",
                    key="cfg_hidden"  # NEW
                )

                max_steps = st.number_input(
                    "Max training steps:",
                    min_value=10, max_value=1000, value=100,
                    help="Number of training epochs",
                    key="cfg_max_steps"  # NEW
                )

                model_params = {
                    'encoder_hidden_size': hidden_size,
                    'max_steps': max_steps
                }

        # Back-testing
        st.markdown("**Optional: rolling back-test**")            
        backtest_mode = st.toggle("Rolling back-test (cross-validation)", key="cfg_backtest")  # NEW key
        if backtest_mode:
            n_windows = st.number_input("Number of windows:", min_value=2, max_value=10, value=3,
                                                key="cfg_windows")  # NEW key
            step_size = st.number_input("Step size:", min_value=1, value=int(horizon),
                                                key="cfg_step")  # NEW key
            needed = int(horizon) * int(n_windows) + int(season_length)
            if len(data) < needed:
                st.error(f"❌ Need {needed} rows for {n_windows} windows of h={horizon}; you have {len(data)}. "
                                "Lower the horizon or number of windows.")
                st.stop()
        # Prepare parameters dictionary
        params = {
            'freq': freq,
            'season_length': season_length,
            'horizon': horizon,
            'model_params': model_params
        }

        if ml_picks:
            params['lags'] = lags

        if nn_picks:
            params['input_size'] = input_size

        st.subheader("Step 4. Launch")
        if st.button("LAUNCH\nFORECAST", key="launch"):
            all_results = {}
            progress = st.progress(0.0, text="Warming up the flux capacitor...")
            for i, (family, model) in enumerate(selections, start=1):
                label = f"{family}: {model}"
                progress.progress(i / len(selections),
                                  text=f"{int(88 * i / len(selections))} MPH: running {label}")                
                if backtest_mode:
                    res = run_backtest(family, model, data, params, n_windows, step_size)
                else:
                    res = run_forecast(module_type=family, model_type=model, strategy=strategy,
                                       train_df=train_df, test_df=test_df, params=params)
                if res is not None:
                    all_results[label] = res
            progress.empty()
            st.toast("Great Scott! Forecast complete.")
            st.session_state.forecast_results = all_results or None

        all_results = st.session_state.forecast_results
        if all_results:
            st.markdown("<div style='height:6px;background:linear-gradient(90deg,#ffb000,#ff3b30,#7a1f1f,transparent);"
                        "border-radius:3px;margin:1.5rem 0'></div>", unsafe_allow_html=True)            
            st.header("Results")
            is_cv = "cv_df" in next(iter(all_results.values()))
            sort_col = "rmse"

            # Rank first (no display yet) so the chart knows the top models
            lb = pd.DataFrame({m: r["metrics"] for m, r in all_results.items()}).T
            cols_show = [c for c in ["mae", "rmse", "mape", "smape", "mase"] if c in lb.columns]
            lb = lb[cols_show].sort_values(sort_col)
            lb.insert(0, "rank", range(1, len(lb) + 1))

            # ---- 1. The visual ----
            if is_cv:
                top_n = st.radio("Show top:", [2, 3], horizontal=True, index=1)
                fig = plot_top_models_cv(all_results, data, list(lb.index[:top_n]))
            else:
                fig = plot_model_comparison(all_results, title="Forecast vs actual")
            st.plotly_chart(fig, width="stretch")

            # ---- 2. Model by model cards ----
            st.subheader("Model by model")
            labels = list(all_results)
            for row in range(0, len(labels), 3):
                cols = st.columns(3)
                for col, label in zip(cols, labels[row:row + 3]):
                    family, model = label.split(": ")
                    res = all_results[label]
                    with col.container(border=True):
                        st.markdown(f"<b style='color:{FAMILY_COLORS[family]}'>{family}</b><br>"
                                    f"<span style='font-size:1.3rem'>{model}</span>", unsafe_allow_html=True)
                        st.caption(MODEL_BLURBS.get(model, ""))
                        k1, k2 = st.columns(2)
                        k1.metric("RMSE", f"{res['metrics']['rmse']:.2f}")
                        k2.metric("MAPE", f"{res['metrics']['mape']:.1f}%")

            # ---- 3. Leaderboard table ----
            st.subheader("Leaderboard")
            st.dataframe(lb.style.format("{:.2f}", subset=cols_show)
                         .highlight_min(subset=cols_show, color="#E6D5B8"), width="stretch")
            st.success(f"Lowest RMSE{' (averaged over windows)' if is_cv else ''}: {lb.index[0]}")
            st.caption("Lower is better for every column. RMSE punishes big misses; MAPE is error as a %; "
                       "MASE below 1 means the model beat a seasonal-naive guess.")

            # ---- Download ----
            st.subheader("Take it with you")
            key = "cv_df" if is_cv else "forecasts"
            combined = pd.concat([r[key].assign(model=m) for m, r in all_results.items()], ignore_index=True)
            st.download_button("Download all results (CSV)", combined.to_csv(index=False),
                               file_name="backpack_to_the_future_results.csv", mime="text/csv")
            
        for fam, slot in [("StatsForecast", slot_stats), ("MLForecast", slot_ml), ("NeuralForecast", slot_nn)]:
            fill_family_chart(slot, fam, st.session_state.forecast_results, train_df, season_length)


if __name__ == "__main__":
    main()
