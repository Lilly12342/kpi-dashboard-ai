import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="Store KPI Dashboard + AI", layout="wide")
st.title("Store KPI Dashboard")


# Load the dummy sales data once and keep it in cache
@st.cache_data
def load_data():
    data = pd.read_csv("sales_data.csv", parse_dates=["date"])
    return data


data = load_data()

# ---------------- DASHBOARD (same as Task 1) ----------------

# Filter: one selectbox for the region that updates the whole dashboard
regions = ["All"] + sorted(data["region"].unique())
selected_region = st.selectbox("Region", regions)

df = data
if selected_region != "All":
    df = data[data["region"] == selected_region]

# "Yesterday" = the most recent day in the data
yesterday = df["date"].max()
df_yesterday = df[df["date"] == yesterday]

total_revenue = df_yesterday["revenue"].sum()
number_of_orders = df_yesterday["order_id"].nunique()
if number_of_orders > 0:
    average_order_value = total_revenue / number_of_orders
else:
    average_order_value = 0

st.subheader(f"Yesterday's business ({yesterday:%d.%m.%Y})")
col1, col2, col3 = st.columns(3)
col1.metric("Total revenue", f"€ {total_revenue:,.2f}")
col2.metric("Number of orders", number_of_orders)
col3.metric("Average order value", f"€ {average_order_value:,.2f}")

st.subheader("Daily revenue (last 30 days)")
start_date = yesterday - pd.Timedelta(days=29)
df_last_30 = df[df["date"] >= start_date]
daily_revenue = df_last_30.groupby("date")["revenue"].sum()
st.line_chart(daily_revenue)

st.subheader("Revenue by product category (last 30 days)")
category_revenue = df_last_30.groupby("category")["revenue"].sum().sort_values(ascending=False)
st.bar_chart(category_revenue)

# ---------------- AI ASSISTANT (Task 2) ----------------

st.header("AI Assistant")
st.caption("Ask e.g.: 'What was the revenue in the last 30 days?' or "
           "'Revenue of the previous week by region?'")


# Turn one time period of the data into a short text summary
def summarize_period(name, period):
    text = f"\n## {name}\n"
    text += f"Total revenue: {period['revenue'].sum():.2f} EUR, "
    text += f"orders: {period['order_id'].nunique()}\n"
    text += "Revenue by category:\n"
    text += period.groupby("category")["revenue"].sum().round(2).to_string() + "\n"
    text += "Revenue by region:\n"
    text += period.groupby("region")["revenue"].sum().round(2).to_string() + "\n"
    return text


# Build the facts the AI is allowed to use (always from ALL data, not the filter)
last_day = data["date"].max()
last_7_days = data[data["date"] > last_day - pd.Timedelta(days=7)]
last_30_days = data[data["date"] > last_day - pd.Timedelta(days=30)]
this_monday = last_day - pd.Timedelta(days=last_day.weekday())
previous_week = data[(data["date"] >= this_monday - pd.Timedelta(days=7))
                     & (data["date"] < this_monday)]
daily_total = data.groupby(data["date"].dt.strftime("%Y-%m-%d"))["revenue"].sum().round(2)

facts = f"Today is the day after {last_day:%Y-%m-%d}. Currency: EUR.\n"
facts += summarize_period(f"Last 30 days (until {last_day:%Y-%m-%d})", last_30_days)
facts += summarize_period(f"Last 7 days (until {last_day:%Y-%m-%d})", last_7_days)
facts += summarize_period(
    f"Previous week (Monday {this_monday - pd.Timedelta(days=7):%Y-%m-%d} "
    f"to Sunday {this_monday - pd.Timedelta(days=1):%Y-%m-%d})", previous_week)
facts += "\n## Daily revenue (all shops)\n" + daily_total.to_string()

system_prompt = (
    "You are a helpful sales assistant for a store manager. "
    "Answer only with the sales data below. If the data does not contain the answer, say so. "
    "Present numbers clearly, e.g. as a short list or table.\n" + facts
)

# The API key is read from Streamlit secrets, it is NOT written in the code
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

# Remember the chat history between reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show all earlier messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input box for a new question
question = st.chat_input("Ask about revenue...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Send the whole conversation to Gemini (Gemini calls the AI role "model")
    history = []
    for message in st.session_state.messages:
        role = "model" if message["role"] == "assistant" else "user"
        history.append(types.Content(role=role, parts=[types.Part(text=message["content"])]))

    # Show "Thinking..." while we wait for the answer
    with st.spinner("Thinking..."):
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=history,
            config=types.GenerateContentConfig(system_instruction=system_prompt),
        )
    answer = response.text

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)
