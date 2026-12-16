import io
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    RateLimitError,
)


st.set_page_config(page_title="Fundraising insights", page_icon="💛", layout="wide")
load_dotenv()

REQUIRED_COLUMNS = {"donation_id", "donor_ref", "campaign", "amount", "donated_on"}
DEFAULT_MODEL = "openai/gpt-oss-120b"


def load_api_key():
    try:
        secret_key = st.secrets.get("GROQ_API_KEY")
    except (FileNotFoundError, KeyError):
        secret_key = None
    return secret_key or os.getenv("GROQ_API_KEY")


def read_donations(uploaded_file):
    if uploaded_file is None:
        return None, "Upload a CSV file to get started."

    try:
        uploaded_file.seek(0)
        donations = pd.read_csv(
            uploaded_file,
            dtype={"donation_id": "string", "donor_ref": "string", "campaign": "string"},
        )
    except pd.errors.EmptyDataError:
        return None, "The uploaded CSV is empty. Choose a file containing donation records."
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError):
        return None, "The file could not be read as a CSV. Check its format and try again."

    if donations.empty:
        return None, "The uploaded CSV has headers but no donation records."

    donations.columns = donations.columns.astype(str).str.strip().str.lower()
    missing_columns = sorted(REQUIRED_COLUMNS - set(donations.columns))
    if missing_columns:
        return None, "Missing required column(s): " + ", ".join(missing_columns)

    donations = donations.copy()
    donations["amount"] = pd.to_numeric(donations["amount"], errors="coerce")
    donations["donated_on"] = pd.to_datetime(donations["donated_on"], errors="coerce")

    invalid_amounts = (
        donations["amount"].isna()
        | (donations["amount"] < 0)
        | donations["amount"].isin([float("inf"), float("-inf")])
    )
    invalid_dates = donations["donated_on"].isna()
    missing_values = donations[["donation_id", "donor_ref", "campaign"]].isna().any(axis=1)
    blank_values = donations[["donation_id", "donor_ref", "campaign"]].astype(str).apply(
        lambda column: column.str.strip().eq("")
    ).any(axis=1)
    invalid_rows = invalid_amounts | invalid_dates | missing_values | blank_values
    if invalid_rows.any():
        return (
            None,
            f"{int(invalid_rows.sum())} row(s) have a missing required value, invalid date, "
            "or invalid/negative amount. Correct the CSV and upload it again.",
        )
    if donations["donation_id"].duplicated().any():
        return None, "Duplicate donation_id values were found. Each donation must have a unique ID."

    donations["donated_on"] = donations["donated_on"].dt.normalize()
    return donations, None


def summarize(donations):
    donor_gifts = donations.groupby("donor_ref")["donation_id"].nunique()
    donor_count = int(donor_gifts.size)
    repeat_donors = int((donor_gifts > 1).sum())
    return {
        "total": float(donations["amount"].sum()),
        "donation_count": int(len(donations)),
        "donor_count": donor_count,
        "repeat_rate": (repeat_donors / donor_count * 100) if donor_count else 0.0,
        "average_gift": float(donations["amount"].mean()) if len(donations) else 0.0,
    }


def make_client(api_key):
    return Groq(api_key=api_key, timeout=30.0, max_retries=1)


def generate_text(client, model, prompt, max_tokens):
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You write accurate, respectful nonprofit fundraising copy. "
                        "Use only facts supplied in the user message. Never invent outcomes, "
                        "donor details, statistics, or promises."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=max_tokens,
        )
    except AuthenticationError as error:
        raise RuntimeError("Groq rejected the API key. Check GROQ_API_KEY.") from error
    except RateLimitError as error:
        raise RuntimeError("Groq rate limit reached. Wait a moment and try again.") from error
    except (APITimeoutError, APIConnectionError) as error:
        raise RuntimeError("Could not connect to Groq. Check your connection and try again.") from error
    except (BadRequestError, APIError) as error:
        raise RuntimeError(f"Groq could not complete the request: {error}") from error

    try:
        result = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError) as error:
        raise RuntimeError("Groq returned an invalid response. Please try again.") from error
    if not isinstance(result, str) or not result.strip() or len(result) > 6000:
        raise RuntimeError("Groq returned empty or invalid text. Please try again.")
    return result.strip()


def is_valid_board_summary(text, month, total):
    normalized_text = text.replace(",", "")
    expected_total = f"{total:.2f}"
    return (
        len(text.split()) >= 15
        and month in text
        and expected_total in normalized_text
    )


def make_bulk_letter(campaign, amount, donated_on, repeat_donor, impact):
    gift = f"{amount:,.2f}"
    gift_date = donated_on.strftime("%B %d, %Y").replace(" 0", " ")
    if repeat_donor:
        opening = "Thank you for standing with us again. Your continued generosity means a great deal."
    else:
        opening = "Welcome, and thank you for making your first gift. We are glad to have you with us."
    return (
        f"Dear [Donor Name],\n\n"
        f"{opening}\n\n"
        f"Your gift of {gift} to our {campaign} campaign on {gift_date} supports this work. "
        f"{impact}\n\n"
        "We are grateful for your support.\n\n"
        "With appreciation,\n[Organization Name]"
    )


st.title("Fundraising insights")
st.caption("Explore donation performance, prepare donor communications, and brief your board.")

uploaded_file = st.file_uploader("Upload donation data (CSV)", type=["csv"])
donations, file_error = read_donations(uploaded_file)
if file_error:
    if uploaded_file is None:
        st.info(file_error)
    else:
        st.error(file_error)

if donations is not None:
    st.subheader("Donation data preview")
    st.dataframe(donations.head(100), use_container_width=True, hide_index=True)
    if len(donations) > 100:
        st.caption(f"Showing the first 100 of {len(donations):,} rows.")

    st.subheader("Fundraising performance")
    campaign_options = sorted(donations["campaign"].unique().tolist())
    selected_campaigns = st.multiselect(
        "Campaigns", campaign_options, default=campaign_options, key="campaign_filter"
    )
    date_min = donations["donated_on"].min().date()
    date_max = donations["donated_on"].max().date()
    date_range = st.date_input(
        "Donation date range",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max,
        key="date_filter",
    )

    if len(date_range) == 2:
        start_date, end_date = date_range
        filtered = donations[
            donations["campaign"].isin(selected_campaigns)
            & donations["donated_on"].dt.date.between(start_date, end_date)
        ].copy()
    else:
        filtered = donations.iloc[0:0].copy()

    if filtered.empty:
        st.warning("No donation records match these filters.")
    else:
        metrics = summarize(filtered)
        metric_columns = st.columns(5)
        metric_columns[0].metric("Donations", f"{metrics['donation_count']:,}")
        metric_columns[1].metric("Total raised", f"{metrics['total']:,.2f}")
        metric_columns[2].metric("Unique donors", f"{metrics['donor_count']:,}")
        metric_columns[3].metric("Repeat-donor rate", f"{metrics['repeat_rate']:.1f}%")
        metric_columns[4].metric("Average gift", f"{metrics['average_gift']:,.2f}")
        st.caption(
            "Repeat-donor rate is the share of unique donor references with more than one "
            "donation in the filtered records."
        )

        campaign_totals = (
            filtered.groupby("campaign", as_index=False)["amount"]
            .sum()
            .sort_values("amount", ascending=False)
        )
        monthly_totals = (
            filtered.assign(month=filtered["donated_on"].dt.to_period("M").astype(str))
            .groupby("month", as_index=False)["amount"]
            .sum()
            .sort_values("month")
        )
        campaign_month_totals = (
            filtered.assign(month=filtered["donated_on"].dt.to_period("M").astype(str))
            .groupby(["month", "campaign"], as_index=False)["amount"]
            .sum()
        )

        chart_columns = st.columns(2)
        with chart_columns[0]:
            st.markdown("**Total donations by campaign**")
            st.bar_chart(campaign_totals.set_index("campaign"), y="amount")
        with chart_columns[1]:
            st.markdown("**Total donations by month**")
            st.bar_chart(monthly_totals.set_index("month"), y="amount")
        with st.expander("Campaign totals by month"):
            st.dataframe(campaign_month_totals, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("AI fundraising tools")
        api_key = load_api_key()
        model = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
        if not api_key:
            st.warning("Set GROQ_API_KEY in Streamlit secrets or a local .env file to enable AI tools.")

        impact = st.text_area(
            "Verified campaign impact",
            placeholder="Describe verified impact for the campaign selected below.",
            help="This text is used only for the selected campaign's letters. Do not enter sensitive donor information.",
            key="campaign_impact",
        ).strip()

        st.markdown("#### Thank-you letter")
        letter_campaign = st.selectbox(
            "Campaign for thank-you letters", selected_campaigns, key="letter_campaign"
        )
        letter_donations = filtered[filtered["campaign"] == letter_campaign]
        donor_counts = donations.groupby("donor_ref")["donation_id"].nunique()
        donor_options = sorted(letter_donations["donor_ref"].unique().tolist())
        selected_donor = st.selectbox("Choose a donor record", donor_options)
        selected_record = (
            letter_donations[letter_donations["donor_ref"] == selected_donor]
            .sort_values(["donated_on", "donation_id"])
            .iloc[-1]
        )
        is_repeat = int(donor_counts.get(selected_donor, 0)) > 1
        tone = "warm and welcoming for a first-time donor" if not is_repeat else "grateful and personal for a repeat donor"
        st.caption("The letter uses [Donor Name] and [Organization Name] placeholders; donor IDs are not sent to Groq.")

        if st.button("Generate thank-you letter", disabled=not api_key, key="generate_letter"):
            if not impact:
                st.error("Enter verified campaign impact before generating a letter.")
            else:
                prompt = (
                    "Write a concise thank-you letter of 100-160 words. Address the recipient as "
                    "[Donor Name] and sign as [Organization Name]. Mention the campaign by its "
                    "exact name and use the supplied impact statement accurately. Do not add "
                    "unsupplied facts, claims, or statistics. Tone: "
                    f"{tone}.\n\n"
                    f"Campaign: {selected_record['campaign']}\n"
                    f"Gift amount: {selected_record['amount']:.2f}\n"
                    f"Gift date: {selected_record['donated_on'].date().isoformat()}\n"
                    f"Verified impact: {impact}"
                )
                try:
                    letter = generate_text(make_client(api_key), model, prompt, 350)
                    if (
                        str(selected_record["campaign"]).casefold() not in letter.casefold()
                        or "[donor name]" not in letter.casefold()
                        or "[organization name]" not in letter.casefold()
                        or impact.casefold() not in letter.casefold()
                    ):
                        st.error(
                            "The generated letter omitted the campaign, verified impact, or required "
                            "name placeholders. Please try again."
                        )
                    else:
                        st.session_state["generated_letter"] = letter
                except RuntimeError as error:
                    st.error(str(error))

        if st.session_state.get("generated_letter"):
            st.text_area(
                "Letter preview",
                value=st.session_state["generated_letter"],
                height=260,
                key="letter_preview",
            )

        st.markdown("#### Monthly board summary")
        month_options = monthly_totals["month"].tolist()
        selected_month = st.selectbox("Choose a month", month_options)
        month_rows = filtered[
            filtered["donated_on"].dt.to_period("M").astype(str) == selected_month
        ]
        month_metrics = summarize(month_rows)
        month_campaigns = (
            month_rows.groupby("campaign")["amount"].sum().sort_values(ascending=False)
        )
        if st.button("Write board summary", disabled=not api_key, key="generate_board_summary"):
            board_facts = {
                "month": selected_month,
                "donation_count": month_metrics["donation_count"],
                "unique_donors": month_metrics["donor_count"],
                "total_raised": round(month_metrics["total"], 2),
                "average_gift": round(month_metrics["average_gift"], 2),
                "repeat_donor_rate_percent": round(month_metrics["repeat_rate"], 1),
                "campaign_totals": {
                    str(campaign): round(float(amount), 2)
                    for campaign, amount in month_campaigns.items()
                },
            }
            prompt = (
                "Write a concise monthly fundraising summary for a nonprofit board (3-5 sentences). "
                "Use only the supplied figures. Do not invent causes, trends, comparisons, outcomes, "
                "or recommendations. Include the reporting month exactly as YYYY-MM and reproduce "
                "total_raised exactly with two decimal places. "
                f"Precomputed pandas results: {board_facts}"
            )
            try:
                board_summary = generate_text(make_client(api_key), model, prompt, 350)
                if not is_valid_board_summary(
                    board_summary, selected_month, board_facts["total_raised"]
                ):
                    st.error(
                        "The generated summary omitted the reporting month or exact total, "
                        "or returned too little text. Please try again."
                    )
                else:
                    st.session_state["board_summary"] = board_summary
            except RuntimeError as error:
                st.error(str(error))

        if st.session_state.get("board_summary"):
            st.text_area(
                "Board summary",
                value=st.session_state["board_summary"],
                height=180,
                key="board_summary_preview",
            )

        st.markdown("#### Bulk thank-you letters")
        st.caption(
            f"Download one placeholder-based letter per donor for the {letter_campaign} campaign. "
            "Bulk letters use a consistent local template; no donor-level data is sent to Groq."
        )
        if impact:
            latest_donations = (
                letter_donations.sort_values(["donated_on", "donation_id"])
                .drop_duplicates("donor_ref", keep="last")
                .copy()
            )
            latest_donations["repeat_donor"] = latest_donations["donor_ref"].map(
                donor_counts
            ).fillna(0).gt(1)
            letters = pd.DataFrame(
                {
                    "donor_ref": latest_donations["donor_ref"].values,
                    "donation_id": latest_donations["donation_id"].values,
                    "campaign": latest_donations["campaign"].values,
                    "letter": [
                        make_bulk_letter(row.campaign, row.amount, row.donated_on, row.repeat_donor, impact)
                        for row in latest_donations.itertuples(index=False)
                    ],
                }
            )
            st.dataframe(letters[["campaign", "letter"]].head(3), use_container_width=True, hide_index=True)
            csv_buffer = io.StringIO()
            letters.to_csv(csv_buffer, index=False)
            st.download_button(
                "Download all letters (CSV)",
                data=csv_buffer.getvalue().encode("utf-8-sig"),
                file_name="fundraising_thank_you_letters.csv",
                mime="text/csv",
            )
        else:
            st.info("Enter verified campaign impact above to prepare bulk letters.")
