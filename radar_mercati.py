"""Radar mercati: prezzi quasi in tempo reale e correlazioni con le notizie mondiali.

Installazione:  pip install streamlit yfinance pandas "scipy>=1.11" requests
Avvio:          streamlit run radar_mercati.py
"""
import time

import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from scipy.stats import false_discovery_control, pearsonr

TITOLI = "^GSPC, ^STOXX50E, FTSEMIB.MI, AAPL, ENI.MI, GC=F, CL=F, NG=F, EURUSD=X, BTC-USD, TLT"
EVENTI = """Guerra = (war OR military OR missile)
Inflazione = inflation
Banche centrali = ("interest rate" OR "central bank")
Energia = (OPEC OR "oil supply" OR "gas supply")
Dazi = (tariffs OR "trade war")
Intelligenza artificiale = "artificial intelligence"
"""

st.set_page_config(page_title="Radar mercati", layout="wide")
st.title("Radar mercati")

with st.sidebar:
    tickers = [t.strip() for t in st.text_area("Titoli (simboli Yahoo Finance)", TITOLI).split(",") if t.strip()]
    testo = st.text_area("Eventi, uno per riga: Nome = ricerca in inglese", EVENTI, height=220)
    ritardo_max = st.slider("Ritardo massimo tra notizia e prezzo (giorni di borsa)", 0, 5, 3)
    avvia = st.button("Calcola le correlazioni", type="primary")

eventi = dict(
    (a.strip(), b.strip())
    for a, b in (r.split("=", 1) for r in testo.splitlines() if "=" in r)
)


@st.cache_data(ttl=60)
def ultimi_prezzi(simboli):
    return yf.download(list(simboli), period="5d", interval="1m", progress=False, auto_adjust=True)["Close"]


@st.cache_data(ttl=3600)
def storico(simboli):
    return yf.download(list(simboli), period="3mo", interval="1d", progress=False, auto_adjust=True)["Close"]


@st.cache_data(ttl=3600, show_spinner=False)
def notizie(ricerca):
    """Quota giornaliera della copertura mondiale dedicata al tema (GDELT)."""
    time.sleep(5.5)  # GDELT chiede di distanziare le richieste
    r = requests.get(
        "https://api.gdeltproject.org/api/v2/doc/doc",
        params={"query": ricerca, "mode": "timelinevol", "timespan": "3months", "format": "json"},
        timeout=30,
    )
    r.raise_for_status()
    punti = r.json()["timeline"][0]["data"]
    serie = pd.Series(
        [p["value"] for p in punti],
        index=pd.to_datetime([p["date"] for p in punti], utc=True).tz_localize(None).normalize(),
    )
    return serie.groupby(level=0).mean()


@st.fragment(run_every=60)
def quotazioni():
    st.subheader("Ultime quotazioni")
    try:
        prezzi = ultimi_prezzi(tuple(tickers))
        righe = [
            {"Titolo": t, "Ultimo": prezzi[t].dropna().iloc[-1], "Aggiornato": prezzi[t].dropna().index[-1]}
            for t in prezzi.columns if prezzi[t].notna().any()
        ]
        st.dataframe(pd.DataFrame(righe), hide_index=True)
    except Exception as e:
        st.warning(f"Quotazioni non disponibili: {e}")


def correlazioni():
    prezzi = storico(tuple(tickers))
    serie = {}
    barra = st.progress(0.0, "Scarico le notizie")
    for i, (nome, ricerca) in enumerate(eventi.items(), 1):
        try:
            serie[nome] = notizie(ricerca)
        except Exception as e:
            st.warning(f"{nome}: notizie non disponibili ({e})")
        barra.progress(i / len(eventi), "Scarico le notizie")
    barra.empty()

    oggi = pd.Timestamp.now().normalize()
    risultati = []
    for t in prezzi.columns:
        p = prezzi[t].dropna()
        p = p[p.index < oggi]  # esclude la giornata non ancora chiusa
        rend = p.pct_change().dropna()
        for nome, s in serie.items():
            # le notizie di weekend e festivi contano per la seduta successiva
            pos = rend.index.searchsorted(s.index)
            valide = pos < len(rend)
            per_seduta = s[valide].groupby(rend.index[pos[valide]]).mean()
            variazione = per_seduta.diff()
            for lag in range(ritardo_max + 1):
                d = pd.concat([rend, variazione.shift(lag)], axis=1).dropna()
                if len(d) < 30 or d.iloc[:, 1].std() == 0 or d.iloc[:, 0].std() == 0:
                    continue
                r, pv = pearsonr(d.iloc[:, 0], d.iloc[:, 1])
                risultati.append(
                    {"Titolo": t, "Evento": nome, "Ritardo": lag, "Correlazione": r, "p": pv, "Giorni": len(d)}
                )
    out = pd.DataFrame(risultati)
    if not out.empty:
        # corregge per il fatto che si provano centinaia di combinazioni
        out["p corretto"] = false_discovery_control(out["p"])
    return out


quotazioni()

if avvia:
    st.session_state["ris"] = correlazioni()

ris = st.session_state.get("ris")
if ris is None:
    st.info("Premi «Calcola le correlazioni» nella barra laterale.")
elif ris.empty:
    st.warning("Dati insufficienti per calcolare le correlazioni.")
else:
    solidi = ris[ris["p corretto"] < 0.05]
    st.subheader("Legami che superano il controllo statistico")
    if solidi.empty:
        st.write("Nessuno. Con tre mesi di dati è un risultato normale: meglio nessun segnale che uno falso.")
    else:
        st.dataframe(solidi.sort_values("p corretto"), hide_index=True)

    st.subheader("Mappa titoli ed eventi (stesso giorno)")
    mappa = ris[ris["Ritardo"] == 0].pivot(index="Titolo", columns="Evento", values="Correlazione")
    st.dataframe(mappa.style.background_gradient(cmap="RdBu", vmin=-0.6, vmax=0.6).format("{:.2f}"))

    st.subheader("Tutti i risultati, anche quelli probabilmente casuali")
    st.dataframe(ris.sort_values("p"), hide_index=True)
    st.download_button("Scarica in CSV", ris.to_csv(index=False), "correlazioni.csv")

st.caption("Una correlazione non dimostra una causa. Non è una consulenza finanziaria.")
