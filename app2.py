
import os
import io
import json
import csv
from datetime import datetime

import streamlit as st
import pandas as pd

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image


# =====================================================
# 1. CONFIGURATION
# =====================================================

load_dotenv()

API_KEY = os.environ.get("GEMINI_API_KEY")

st.set_page_config(
    page_title="AI Document Intelligence",
    page_icon="📄",
    layout="wide"
)

MODEL_NAME = "gemini-3.6-flash"

client = None

if API_KEY:
    client = genai.Client(api_key=API_KEY)


# =====================================================
# 2. SESSION STATE
# =====================================================

if "scan_result" not in st.session_state:
    st.session_state.scan_result = None

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

if "document_image" not in st.session_state:
    st.session_state.document_image = None


# =====================================================
# 3. CUSTOM STYLING
# =====================================================

st.markdown("""
<style>

.main-title {
    font-size: 34px;
    font-weight: bold;
    color: #2563EB;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

.metric-card {
    background-color: #f1f5f9;
    padding: 18px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. SIDEBAR
# =====================================================

with st.sidebar:

    st.title("📄 AI Scanner")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Document Scanner",
            "Scan History",
            "About"
        ]
    )

    st.divider()

    st.caption("Powered by Google Gemini AI")

    if client is None:
        st.error("Gemini API key not configured.")
    else:
        st.success("AI Engine Connected")


# =====================================================
# 5. AI EXTRACTION PROMPT
# =====================================================

AI_PROMPT = """
You are an advanced AI document intelligence system.

Analyze the uploaded image carefully.

First, identify the document type.

Possible types:
- Receipt
- Invoice
- Handwritten Note
- Letter
- Bank Statement
- Form
- Contract
- Other

Extract as much useful information as possible.

For receipts and invoices, extract:

- Business name
- Business address
- Document date
- Invoice or receipt number
- Currency
- Subtotal
- Tax
- Discount
- Total
- Payment method
- Items purchased
- Item quantities
- Unit prices
- Item totals
- Expense category

For handwritten notes and other documents:

- Extract the complete readable text.
- Identify important names, dates and amounts.
- Summarize the document.
- Extract important key-value information.

IMPORTANT:
1. Do not invent information.
2. Use null when information is unavailable.
3. Preserve the original currency.
4. Do not assume an unreadable value.
5. Identify uncertain handwriting.
6. Calculate item totals only when the values are
   sufficiently clear.
7. Distinguish printed text from uncertain handwriting.

Return ONLY valid JSON using this structure:

{
  "document_type": "",
  "business_name": null,
  "business_address": null,
  "document_date": null,
  "document_number": null,
  "currency": null,
  "subtotal": null,
  "tax": null,
  "discount": null,
  "total": null,
  "payment_method": null,
  "expense_category": null,
  "items": [
    {
      "item_name": "",
      "quantity": 0,
      "unit_price": 0,
      "item_total": 0
    }
  ],
  "extracted_text": "",
  "summary": "",
  "key_information": {
    "field_name": "field_value"
  },
  "uncertainties": []
}

If the document is not a receipt or invoice,
return an empty items list.

Return valid JSON only.
"""


# =====================================================
# 6. IMAGE PROCESSING
# =====================================================

def prepare_image(uploaded_file):

    image = Image.open(uploaded_file)

    # Correct image orientation
    image = image.convert("RGB")

    # Resize very large images
    image.thumbnail((2000, 2000))

    image_buffer = io.BytesIO()

    image.save(
        image_buffer,
        format="JPEG",
        quality=90
    )

    image_bytes = image_buffer.getvalue()

    return image, image_bytes


# =====================================================
# 7. GEMINI EXTRACTION
# =====================================================

def analyze_document(image_bytes):

    response = client.models.generate_content(

        model=MODEL_NAME,

        contents=[
            types.Part.from_bytes(
                data=image_bytes,
                mime_type="image/jpeg"
            ),
            AI_PROMPT
        ],

        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1
        )
    )

    result = json.loads(response.text)

    return result


# =====================================================
# 8. DOWNLOAD FUNCTIONS
# =====================================================

def download_json(data):

    return json.dumps(
        data,
        indent=4,
        ensure_ascii=False
    )


def download_text(data):

    return f"""
DOCUMENT REPORT
===============

Document Type: {data.get('document_type')}

Business: {data.get('business_name')}

Date: {data.get('document_date')}

Document Number: {data.get('document_number')}

Currency: {data.get('currency')}

Total: {data.get('total')}

Category: {data.get('expense_category')}

SUMMARY
-------

{data.get('summary')}

EXTRACTED TEXT
--------------

{data.get('extracted_text')}

UNCERTAINTIES
-------------

{chr(10).join(data.get('uncertainties', []))}
"""


# =====================================================
# 9. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown(
        '<p class="main-title">AI Document Intelligence</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Your intelligent document '
        'and receipt management assistant.</p>',
        unsafe_allow_html=True
    )

    total_scans = len(st.session_state.scan_history)

    total_receipts = sum(
        1 for item in st.session_state.scan_history
        if item.get("document_type", "").lower()
        in ["receipt", "invoice"]
    )

    total_documents = total_scans - total_receipts

    total_spending = sum(
        float(item["total"])
        for item in st.session_state.scan_history
        if isinstance(item.get("total"), (int, float))
        and item.get("total") is not None
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Scans", total_scans)

    col2.metric("Receipts / Invoices", total_receipts)

    col3.metric("Other Documents", total_documents)

    col4.metric(
        "Extracted Amounts",
        f"{total_spending:,.2f}"
    )

    st.divider()

    st.subheader("Welcome to your AI Scanner")

    st.write(
        "Upload documents, extract information, "
        "organize expenses and ask questions about your documents."
    )

    if st.button("Start Scanning", type="primary"):

        st.session_state.scan_result = None

        st.info("Select Document Scanner from the sidebar.")


# =====================================================
# 10. DOCUMENT SCANNER
# =====================================================

elif page == "Document Scanner":

    st.title("📸 Document Scanner")

    st.write(
        "Upload an image or take a picture "
        "of a receipt, invoice or handwritten document."
    )

    left_col, right_col = st.columns([1, 1])

    with left_col:

        st.subheader("Upload Document")

        upload_method = st.radio(
            "Choose input method",
            ["Upload Image", "Use Camera"]
        )

        uploaded_file = None

        if upload_method == "Upload Image":

            uploaded_file = st.file_uploader(
                "Upload document",
                type=["jpg", "jpeg", "png"]
            )

        else:

            uploaded_file = st.camera_input(
                "Take a picture of your document"
            )

        if uploaded_file:

            try:

                image, image_bytes = prepare_image(uploaded_file)

                st.session_state.document_image = image_bytes

                st.image(
                    image,
                    caption="Uploaded Document",
                    use_container_width=True
                )

            except Exception as e:

                st.error(f"Could not open image: {e}")

    with right_col:

        st.subheader("AI Analysis")

        if st.session_state.document_image:

            if st.button(
                "✨ Analyze Document",
                type="primary",
                use_container_width=True,
                disabled=client is None
            ):

                with st.spinner(
                    "Gemini is reading and organizing your document..."
                ):

                    try:

                        result = analyze_document(
                            st.session_state.document_image
                        )

                        st.session_state.scan_result = result

                        st.session_state.scan_history.append(
                            result.copy()
                        )

                        st.success("Document analyzed successfully!")

                    except json.JSONDecodeError:

                        st.error(
                            "The AI returned invalid JSON. "
                            "Please try scanning again."
                        )

                    except Exception as e:

                        st.error(f"Analysis failed: {e}")

        else:

            st.info("Upload or capture a document to begin.")

    # =================================================
    # DISPLAY RESULTS
    # =================================================

    result = st.session_state.scan_result

    if result:

        st.divider()

        st.header("📊 Extracted Information")

        st.caption(
            f"Document type: {result.get('document_type', 'Unknown')}"
        )

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Business",
            result.get("business_name") or "Not found"
        )

        metric2.metric(
            "Document Date",
            result.get("document_date") or "Not found"
        )

        currency = result.get("currency") or ""

        metric3.metric(
            "Total Amount",
            f"{currency} {result.get('total')}"
            if result.get("total") is not None
            else "Not found"
        )

        # ---------------------------------------------
        # RECEIPT ITEMS
        # ---------------------------------------------

        st.subheader("🛒 Extracted Items")

        items = result.get("items", [])

        if items:

            df = pd.DataFrame(items)

            edited_df = st.data_editor(
                df,
                use_container_width=True,
                num_rows="dynamic",
                key="receipt_editor"
            )

            if st.button("Recalculate Item Totals"):

                if {"quantity", "unit_price"}.issubset(
                    edited_df.columns
                ):

                    edited_df["item_total"] = (
                        pd.to_numeric(
                            edited_df["quantity"],
                            errors="coerce"
                        ).fillna(0)
                        *
                        pd.to_numeric(
                            edited_df["unit_price"],
                            errors="coerce"
                        ).fillna(0)
                    )

                    st.session_state.edited_items = edited_df

                    st.success("Item totals recalculated.")

            # Use recalculated data when available
            if "edited_items" in st.session_state:

                edited_df = st.session_state.edited_items

            st.download_button(
                "Download Items as CSV",
                edited_df.to_csv(index=False),
                file_name="receipt_items.csv",
                mime="text/csv"
            )

        else:

            st.info("No receipt items detected.")

        # ---------------------------------------------
        # FINANCIAL SUMMARY
        # ---------------------------------------------

        st.subheader("💰 Financial Summary")

        financial_data = {
            "Subtotal": result.get("subtotal"),
            "Tax": result.get("tax"),
            "Discount": result.get("discount"),
            "Total": result.get("total")
        }

        st.table(
            pd.DataFrame(
                financial_data.items(),
                columns=["Description", "Amount"]
            )
        )

        # ---------------------------------------------
        # TOTAL VERIFICATION
        # ---------------------------------------------

        if items and result.get("total") is not None:

            try:

                calculated_total = sum(
                    float(item.get("item_total") or 0)
                    for item in items
                )

                stated_total = float(result["total"])

                difference = abs(
                    calculated_total - stated_total
                )

                st.subheader("🧮 Receipt Verification")

                if difference < 0.02:

                    st.success(
                        "Item totals match the extracted receipt total."
                    )

                else:

                    st.warning(
                        f"Difference detected: "
                        f"{currency} {difference:.2f}. "
                        "Check taxes, discounts, missing items "
                        "or extraction accuracy."
                    )

            except (TypeError, ValueError):

                st.info("Unable to verify receipt totals.")

        # ---------------------------------------------
        # EXPENSE CATEGORY
        # ---------------------------------------------

        st.subheader("🏷️ Expense Category")

        st.info(
            result.get("expense_category")
            or "No category detected."
        )

        # ---------------------------------------------
        # SUMMARY
        # ---------------------------------------------

        st.subheader("📝 AI Summary")

        st.write(
            result.get("summary") or "No summary available."
        )

        # ---------------------------------------------
        # EXTRACTED TEXT
        # ---------------------------------------------

        with st.expander("View Full Extracted Text"):

            st.text_area(
                "Document text",
                value=result.get("extracted_text") or "",
                height=250
            )

        # ---------------------------------------------
        # KEY INFORMATION
        # ---------------------------------------------

        with st.expander("View Key Information"):

            st.json(result.get("key_information", {}))

        # ---------------------------------------------
        # UNCERTAINTIES
        # ---------------------------------------------

        uncertainties = result.get("uncertainties", [])

        if uncertainties:

            st.warning("Some information needs manual verification.")

            for uncertainty in uncertainties:

                st.write(f"- {uncertainty}")

        # ---------------------------------------------
        # DOWNLOAD CENTRE
        # ---------------------------------------------

        st.divider()

        st.subheader("📥 Export Your Results")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.download_button(
                "Download JSON",
                download_json(result),
                file_name="document_result.json",
                mime="application/json"
            )

        with col2:

            st.download_button(
                "Download Report",
                download_text(result),
                file_name="document_report.txt",
                mime="text/plain"
            )

        with col3:

            if items:

                st.download_button(
                    "Download CSV",
                    pd.DataFrame(items).to_csv(index=False),
                    file_name="document_items.csv",
                    mime="text/csv"
                )


# =====================================================
# 11. SCAN HISTORY
# =====================================================

elif page == "Scan History":

    st.title("🗂️ Scan History")

    history = st.session_state.scan_history

    if history:

        history_df = pd.DataFrame([

            {
                "Document Type": item.get("document_type"),
                "Business": item.get("business_name"),
                "Date": item.get("document_date"),
                "Total": item.get("total"),
                "Category": item.get("expense_category")
            }

            for item in history

        ])

        st.dataframe(
            history_df,
            use_container_width=True
        )

        st.download_button(
            "Download Scan History",
            history_df.to_csv(index=False),
            file_name="scan_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Scan History"):

            st.session_state.scan_history = []

            st.rerun()

    else:

        st.info("No documents have been scanned yet.")


# =====================================================
# 12. ABOUT
# =====================================================

elif page == "About":

    st.title("About AI Document Intelligence")

    st.write("""
    This application uses Google's Gemini AI to understand
    and extract information from documents.

    **Technologies used:**

    - Python
    - Streamlit
    - Google Gemini API
    - Pillow
    - Pandas
    - Python JSON

    **Supported use cases:**

    - Receipt scanning
    - Invoice extraction
    - Handwriting recognition
    - Document summarization
    - Expense classification
    - Structured data extraction
    """)
