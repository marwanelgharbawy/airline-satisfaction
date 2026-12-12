"""Streamlit interface for passenger predictions and survey exploration."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.airline_nn_inference import (
    ARRIVAL_DELAY,
    DEPARTURE_DELAY,
    FALLBACK_COLUMNS,
    FLIGHT_DISTANCE,
    RATING_COLUMNS,
    SATISFIED_THRESHOLD,
    SatisfactionPredictor,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "train.csv"
MODEL_DIR = ROOT / "artifacts" / "neural_network"

CABINS = {"Eco": "Economy", "Eco Plus": "Economy Plus", "Business": "Business"}
PURPOSES = {"Business travel": "Business", "Personal Travel": "Personal"}
LOYALTY = {"Loyal Customer": "Loyal", "disloyal Customer": "Disloyal"}
QUICK_RATINGS = [
    "Online boarding",
    "Seat comfort",
    "Inflight wifi service",
    "Cleanliness",
    "Inflight entertainment",
    "Checkin service",
]
RATING_LABELS = {
    "Inflight wifi service": "In-flight Wi-Fi",
    "Departure/Arrival time convenient": "Flight schedule convenience",
    "Checkin service": "Check-in service",
    "Inflight entertainment": "In-flight entertainment",
    "Inflight service": "In-flight service",
    "Leg room service": "Legroom",
}
RATING_SCALE = {0: "Not applicable", **{n: f"{n} / 5" for n in range(1, 6)}}
DELAY_BANDS = ["On time", "1–15 min", "16–60 min", "61+ min", "Unknown"]
SURVEY_COLUMNS = [
    "Class", "Type of Travel", "Customer Type", "satisfaction", ARRIVAL_DELAY,
    FLIGHT_DISTANCE, DEPARTURE_DELAY, *RATING_COLUMNS,
]


@st.cache_data
def load_survey(path, modified_at):
    return pd.read_csv(path, usecols=SURVEY_COLUMNS)


def survey_data():
    try:
        return load_survey(DATA, DATA.stat().st_mtime_ns)
    except FileNotFoundError:
        st.error("Place the original training CSV at data/train.csv in the project folder.")
    except (OSError, ValueError):
        st.error("Could not read data/train.csv. Check that it is the original training CSV.")
    st.stop()


@st.cache_resource
def load_predictor():
    return SatisfactionPredictor(MODEL_DIR)


def rating_label(column):
    return RATING_LABELS.get(column, column)


def field_label(column):
    return {
        FLIGHT_DISTANCE: "Flight distance",
        DEPARTURE_DELAY: "Departure delay",
        ARRIVAL_DELAY: "Arrival delay",
    }.get(column, rating_label(column))


def rating_inputs(columns):
    answers = {}
    cells = st.columns(2)
    for index, column in enumerate(columns):
        answers[column] = cells[index % 2].selectbox(
            rating_label(column), list(RATING_SCALE), index=None, placeholder="Skipped",
            format_func=RATING_SCALE.get, key=f"rating_{column}",
        )
    return answers


def predict_page():
    st.title("Predict passenger satisfaction")
    st.caption("Post-flight survey · Airline Satisfaction")
    form_area, result_area = st.columns([3, 2], gap="medium")

    with form_area, st.form("passenger"):
        st.subheader("Trip details")
        cabin, purpose, age = st.columns(3)
        answers = {
            "Class": cabin.selectbox(
                "Cabin class", list(CABINS), format_func=CABINS.get, index=None, placeholder="Select"
            ),
            "Type of Travel": purpose.selectbox(
                "Travel purpose", list(PURPOSES), format_func=PURPOSES.get, index=None, placeholder="Select"
            ),
            "Age": age.number_input("Age", min_value=1, max_value=120, step=1, value=None),
        }
        st.subheader("Service ratings")
        answers.update(rating_inputs(QUICK_RATINGS))

        with st.expander("More service ratings"):
            answers.update(rating_inputs([column for column in RATING_COLUMNS if column not in QUICK_RATINGS]))

        with st.expander("Agency data and optional profile"):
            profile, flight = st.columns(2)
            with profile:
                answers["Customer Type"] = st.selectbox(
                    "Loyalty status", list(LOYALTY), format_func=LOYALTY.get, index=None
                )
                answers["Gender"] = st.selectbox("Gender", ["Female", "Male"], index=None)
            with flight:
                answers[FLIGHT_DISTANCE] = st.number_input("Flight distance", min_value=1, step=1, value=None)
                answers[DEPARTURE_DELAY] = st.number_input("Departure delay (min)", min_value=0, step=1, value=None)
                answers[ARRIVAL_DELAY] = st.number_input("Arrival delay (min)", min_value=0, step=1, value=None)

        submitted = st.form_submit_button("Predict satisfaction", type="primary")

    with result_area, st.container(border=True):
        st.subheader("Prediction")
        if not submitted:
            st.write("Enter the trip details and any service ratings, then submit to see the prediction.")
            return

        required = ["Class", "Type of Travel", "Age"]
        if any(answers[column] is None for column in required):
            st.error("Enter the cabin class, travel purpose, and age.")
            return

        survey = survey_data()
        try:
            predictor = load_predictor()
            score, medians, unrated = predictor.predict_passenger(answers, survey[FALLBACK_COLUMNS].median())
        except FileNotFoundError:
            st.error("The fitted model files are missing from artifacts/neural_network/.")
            return

        satisfied = score >= SATISFIED_THRESHOLD
        if satisfied:
            st.success("**Satisfied**")
        else:
            st.error("**Unsatisfied**")

        # TODO: Calibrate and validate confidence scores before displaying them.
        # confidence = score if satisfied else 1 - score
        # confidence_text = ">99.9%" if confidence > 0.999 else f"{confidence:.1%}"
        # st.metric("Model confidence", confidence_text)

        unknown = [column for column in ("Customer Type", "Gender") if answers[column] is None]
        with st.expander("How missing inputs were handled", expanded=True):
            if medians:
                st.markdown("**Training medians**  \n" + ", ".join(map(field_label, medians)))
            if unrated:
                st.markdown("**Marked unrated and filled with training medians**  \n" + ", ".join(map(rating_label, unrated)))
            if unknown:
                labels = ["Loyalty status" if column == "Customer Type" else column for column in unknown]
                st.markdown("**Treated as unknown**  \n" + ", ".join(labels))
            if not (medians or unrated or unknown):
                st.write("No inputs needed a default.")


def cohort_summary(data, group_by):
    groups = {
        "Cabin class": ("Class", CABINS),
        "Travel purpose": ("Type of Travel", PURPOSES),
        "Loyalty status": ("Customer Type", LOYALTY),
    }
    if group_by == "Arrival delay":
        delay = pd.cut(data[ARRIVAL_DELAY], [-1, 0, 15, 60, float("inf")], labels=DELAY_BANDS[:-1])
        cohort = delay.cat.add_categories("Unknown").fillna("Unknown")
        order = DELAY_BANDS
    else:
        column, labels = groups[group_by]
        cohort = data[column].map(labels)
        order = list(labels.values())
    summary = (
        data.assign(group=cohort, satisfied=data["satisfaction"].eq("satisfied"))
        .groupby("group", observed=True)["satisfied"]
        .agg(responses="size", rate="mean")
        .reset_index()
    )
    return summary, order


def show_chart(frame, label, order, rate_title):
    chart = alt.Chart(frame).mark_bar(color="#3274A1").encode(
        x=alt.X("rate:Q", title=rate_title, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("group:N", title=None, sort=order, axis=alt.Axis(labelOverlap=False)),
        tooltip=[
            alt.Tooltip("group:N", title=label),
            alt.Tooltip("rate:Q", title=rate_title, format=".1%"),
            alt.Tooltip("responses:Q", title="Responses", format=","),
        ],
    ).properties(height=max(126, 32 * len(frame)))
    st.altair_chart(chart, width="stretch")


def insights_page():
    st.title("Agency insights")
    st.caption("Historical passenger survey · Training dataset")
    data = survey_data()

    cabin, purpose, group, service = st.columns(4)
    cabin_choice = cabin.selectbox(
        "Cabin class", ["All cabins", *CABINS], format_func=lambda value: CABINS.get(value, value)
    )
    purpose_choice = purpose.selectbox(
        "Travel purpose", ["All purposes", *PURPOSES], format_func=lambda value: PURPOSES.get(value, value)
    )
    group_by = group.selectbox("Group satisfaction by", ["Cabin class", "Travel purpose", "Loyalty status", "Arrival delay"])
    selected_service = service.selectbox("Service", RATING_COLUMNS, index=RATING_COLUMNS.index("Online boarding"), format_func=rating_label)

    if cabin_choice in CABINS:
        data = data[data["Class"].eq(cabin_choice)]
    if purpose_choice in PURPOSES:
        data = data[data["Type of Travel"].eq(purpose_choice)]
    if data.empty:
        st.info("No survey responses match those filters.")
        return

    responses, satisfied = st.columns(2)
    responses.metric("Survey responses", f"{len(data):,}")
    satisfied.metric("Satisfied", f"{data['satisfaction'].eq('satisfied').mean():.1%}")
    overview, breakdown = st.columns(2, gap="medium")

    with overview, st.container(border=True):
        st.subheader(f"Satisfaction by {group_by.lower()}")
        summary, order = cohort_summary(data, group_by)
        show_chart(summary, group_by, order, "Satisfied")
        summary = summary.assign(group=pd.Categorical(summary["group"], categories=order, ordered=True))
        st.dataframe(
            summary.sort_values("group").rename(columns={"group": group_by, "responses": "Responses", "rate": "Satisfied"}),
            column_config={"Satisfied": st.column_config.NumberColumn(format="percent")},
            hide_index=True,
            width="stretch",
        )

    with breakdown, st.container(border=True):
        st.subheader(f"{rating_label(selected_service)} ratings")
        order = [*map(str, range(1, 6)), "Unrated (0)"]
        counts = data[selected_service].value_counts().reindex([1, 2, 3, 4, 5, 0], fill_value=0)
        summary = pd.DataFrame({"group": order, "responses": counts.to_numpy(), "rate": counts.to_numpy() / len(data)})
        show_chart(summary, "Rating", order, "Share of responses")
        st.caption("A recorded 0 is shown as unrated.")


st.set_page_config(page_title="Airline Satisfaction", layout="wide")
st.navigation(
    [st.Page(predict_page, title="Predict", default=True), st.Page(insights_page, title="Agency insights", url_path="insights")],
    position="top",
).run()
