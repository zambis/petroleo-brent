import ipeadatapy as ip
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA
import streamlit as st

st.markdown(
    """
    <style>
    /* Centraliza o container das abas (st.tabs) */
    .stTabs [data-baseweb="tab-list"] {
        justify-content: center;
        gap: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.set_page_config(
    page_title="Previsão Petróleo Brent | Tech Challenge",
    page_icon="🛢️",
    layout="wide",
)

st.title("🛢️ Sistema de Apoio à Decisão — Previsão Petróleo Brent (US$)")
st.markdown(
    "Monitoramento diário e projeção para o próximo pregão útil com base na série histórica oficial (IPEA / EIA)."
)

@st.cache_data(ttl=3600)
def carregar_dados_atualizados():
  df_raw = ip.timeseries("EIA366_PBRENT366").reset_index()
  df_raw = df_raw[["DATE", "VALUE (US$)"]].rename(
      columns={"DATE": "data", "VALUE (US$)": "preco"}
  )
  df_raw["data"] = pd.to_datetime(df_raw["data"])
  df_raw = (
      df_raw.dropna(subset=["preco"])
      .drop_duplicates("data")
      .sort_values("data")
      .reset_index(drop=True)
  )
  return df_raw

def prever_ridge_pkl(df_hist, proxima_data_util):
  df_feat = df_hist.copy()
  df_feat["diff_1"] = df_feat["preco"].diff(1)
  df_feat["dia_semana"] = proxima_data_util.dayofweek
  df_feat["mes"] = proxima_data_util.month

  for lag in [1, 2, 3, 5, 10, 21]:
    df_feat[f"lag_diff_{lag}"] = df_feat["diff_1"].shift(lag - 1)

  df_feat["dist_mm5"] = df_feat["preco"] - df_feat["preco"].rolling(5).mean()
  df_feat["dist_mm21"] = df_feat["preco"] - df_feat["preco"].rolling(21).mean()
  df_feat["volatilidade_5"] = df_feat["diff_1"].rolling(5).std()
  df_feat["volatilidade_21"] = df_feat["diff_1"].rolling(21).std()

  features_cols = [
      "dia_semana",
      "mes",
      "lag_diff_1",
      "lag_diff_2",
      "lag_diff_3",
      "lag_diff_5",
      "lag_diff_10",
      "lag_diff_21",
      "dist_mm5",
      "dist_mm21",
      "volatilidade_5",
      "volatilidade_21",
  ]
  X_hoje = df_feat[features_cols].iloc[[-1]]
  modelo_ridge = joblib.load("modelo_ridge_brent.pkl")
  diff_previsto = float(modelo_ridge.predict(X_hoje)[0])
  return float(df_hist["preco"].iloc[-1]) + diff_previsto

with st.spinner("Buscando cotações mais recentes do Petróleo Brent (IPEA)..."):
  df = carregar_dados_atualizados()

aba_decisao, aba_validacao = st.tabs(
    ["📈 Previsão Próximo Pregão", "🧪 Validação & Ranking dos Modelos"]
)

with aba_decisao:
  ultimo_preco = float(df["preco"].iloc[-1])
  ultima_data_dt = df["data"].iloc[-1]
  ultima_data_str = ultima_data_dt.strftime("%d/%m/%Y")
  proxima_data_dt = ultima_data_dt + pd.offsets.BDay(1)
  proxima_data_str = proxima_data_dt.strftime("%d/%m/%Y")

  # Título centralizado em negrito
  st.markdown(
      "<p style='text-align: center; font-weight: bold; margin-bottom: 5px;'>"
      "Selecione o modelo preditivo para projeção:"
      "</p>",
      unsafe_allow_html=True,
  )

  # Centraliza as opções do radio usando colunas
  _, col_centro, _ = st.columns([1, 2.5, 1])

  with col_centro:
    escolha_modelo = st.radio(
        "Selecione o modelo preditivo para projeção:",
        [
            "ARIMA (5,1,0) — Campeão Geral (Estatístico)",
            "Regressão Linear Ridge (.pkl) — Campeã Machine Learning",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

  st.divider()

  if "ARIMA" in escolha_modelo:
    modelo_arima = ARIMA(df["preco"].values, order=(5, 1, 0)).fit()
    previsao_proximo_dia = float(modelo_arima.forecast(steps=1)[0])
    mae_ref, mape_ref, nome_curto = "± US$ 3,49", "3,10%", "ARIMA (5,1,0)"
  else:
    previsao_proximo_dia = prever_ridge_pkl(df, proxima_data_dt)
    mae_ref, mape_ref, nome_curto = "± US$ 3,53", "3,15%", "Ridge (ML)"

  variacao_usd = previsao_proximo_dia - ultimo_preco
  variacao_pct = (variacao_usd / ultimo_preco) * 100

  col1, col2, col3, col4 = st.columns(4)
  col1.metric(
      f"Último Fechamento Oficial ({ultima_data_str})",
      f"US$ {ultimo_preco:.2f}",
  )
  col2.metric(
      f"Projeção p/ {proxima_data_str} ({nome_curto})",
      f"US$ {previsao_proximo_dia:.2f}",
      delta=f"{variacao_usd:+.2f} US$ ({variacao_pct:+.2f}%)",
  )
  col3.metric("Erro Médio Histórico (MAE)", mae_ref)
  col4.metric("Erro Percentual (MAPE)", mape_ref)

  st.caption(
      f"ℹ️ A base oficial EIA/IPEA possui defasagem natural de divulgação; o último dado disponível é de **{ultima_data_str}** e a projeção aponta para o pregão útil seguinte (**{proxima_data_str}**)."
  )
  st.divider()

  dias_visualizacao = st.slider(
      "Janela de histórico para visualização (pregões):", 30, 365, 90
  )
  df_plot = df.iloc[-dias_visualizacao:]

  fig = go.Figure()
  fig.add_trace(
      go.Scatter(
          x=df_plot["data"],
          y=df_plot["preco"],
          mode="lines",
          name="Fechamento Histórico (US$)",
          line=dict(color="#1f77b4", width=2),
      )
  )
  # Apenas linha tracejada conectando o último fechamento à projeção D+1
  fig.add_trace(
      go.Scatter(
          x=[ultima_data_dt, proxima_data_dt],
          y=[ultimo_preco, previsao_proximo_dia],
          mode="lines",
          name=f"Projeção {nome_curto} ({proxima_data_str})",
          line=dict(color="#ff7f0e", width=2, dash="dash"),
      )
  )
  fig.update_layout(
      title=f"Histórico Recente e Projeção ({nome_curto}) — Petróleo Brent",
      xaxis_title="Data",
      yaxis_title="Preço (US$ / barril)",
      hovermode="x unified",
  )
  st.plotly_chart(fig, use_container_width=True)

with aba_validacao:
  st.subheader("Comparativo de Modelos (Backtest nos últimos 63 pregões)")
  try:
    df_rank = pd.read_csv("ranking_modelos.csv")
    df_bt = pd.read_csv("backtest_brent.csv")
    df_bt["data"] = pd.to_datetime(df_bt["data"])

    st.dataframe(df_rank, use_container_width=True, hide_index=True)

    fig_bt = go.Figure()
    fig_bt.add_trace(
        go.Scatter(
            x=df_bt["data"],
            y=df_bt["preco"],
            name="Preço Real",
            line=dict(color="black", width=2),
        )
    )
    fig_bt.add_trace(
        go.Scatter(
            x=df_bt["data"],
            y=df_bt["previsao_arima"],
            name="ARIMA (5,1,0) - Campeão",
            line=dict(color="#ff7f0e", dash="dot"),
        )
    )
    fig_bt.add_trace(
        go.Scatter(
            x=df_bt["data"],
            y=df_bt["previsao_ridge"],
            name="Ridge (ML)",
            line=dict(color="#2ca02c", dash="dash"),
        )
    )
    fig_bt.update_layout(
        title="Aderência das Previsões vs. Preço Real (Janela de Teste)",
        yaxis_title="US$",
    )
    st.plotly_chart(fig_bt, use_container_width=True)
  except FileNotFoundError:
    st.info(
        "Adicione os arquivos 'ranking_modelos.csv' e 'backtest_brent.csv' na pasta do projeto para visualizar o backtest."
    )
