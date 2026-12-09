
from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    HRFlowable
)


def generate_pdf_report(question, answer, chart_fig=None):

    pdf_buffer = BytesIO()

    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=50,
        bottomMargin=50
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=20,
        spaceAfter=10
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=13,
        spaceBefore=15,
        spaceAfter=8
    )

    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontSize=10,
        leading=15,
        spaceAfter=7
    )

    story = []

    # Report title
    story.append(
        Paragraph("AI Data Analyst Report", title_style)
    )

    story.append(
        Paragraph(
            f"Generated on: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        HRFlowable(
            width="100%",
            thickness=1,
            color=colors.grey
        )
    )

    # User's question
    story.append(
        Paragraph("Analysis Request", heading_style)
    )

    story.append(
        Paragraph(escape(question), body_style)
    )

    # Analysis answer
    story.append(
        Paragraph("Analysis Results", heading_style)
    )

    for line in answer.split("\n"):

        line = line.strip()

        if not line:
            story.append(Spacer(1, 5))
            continue

        # Basic Markdown formatting
        line = line.replace("**", "")
        line = line.replace("`", "")

        if line.startswith("#"):
            line = line.lstrip("#").strip()
            story.append(
                Paragraph(escape(line), heading_style)
            )

        elif line.startswith("- ") or line.startswith("* "):
            line = "• " + line[2:]
            story.append(
                Paragraph(escape(line), body_style)
            )

        else:
            story.append(
                Paragraph(escape(line), body_style)
            )

    # Include chart if available
    if chart_fig is not None:

        story.append(
            Paragraph("Data Visualization", heading_style)
        )

        chart_buffer = BytesIO()

        chart_fig.update_layout(
            template="plotly_white",
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(
            color="black"
            )
        )

        chart_fig.write_image(
            chart_buffer,
            format="png",
            width=1000,
            height=600,
            scale=2
        )


        chart_buffer.seek(0)

        story.append(
            Image(
                chart_buffer,
                width=6.5 * inch,
                height=3.9 * inch
            )
        )

    # Build PDF
    doc.build(story)

    pdf_buffer.seek(0)

    return pdf_buffer.getvalue()
