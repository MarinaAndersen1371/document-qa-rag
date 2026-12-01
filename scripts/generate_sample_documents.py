from pathlib import Path

import pymupdf
from docx import Document

OUTPUT_DIR = Path("data/documents")


EMPLOYEE_HANDBOOK = """
NORTHSTAR TECHNOLOGIES
EMPLOYEE HANDBOOK
Version 1.0

1. Working Hours

The standard working week at Northstar Technologies consists of
40 hours, Monday through Friday.

Employees normally work from 09:00 to 17:30, including a
30-minute unpaid lunch break.

2. Remote Work Policy

Employees may work remotely up to three days per week.
Remote work arrangements must be approved by their direct manager.

Employees working remotely must remain available during core
business hours, from 10:00 to 16:00.

3. Annual Leave

Full-time employees receive 25 days of paid annual leave per
calendar year, excluding public holidays.

Leave requests must be submitted at least 10 working days
before the intended start date.

4. Sick Leave

Employees must notify their manager before 09:00 on the first
day of sickness.

A medical certificate is required for absences exceeding
three consecutive working days.

5. Equipment

Northstar Technologies provides employees with a company laptop
and necessary software licenses.

Employees are responsible for protecting company equipment
and reporting damaged or lost devices immediately.
"""


IT_SECURITY_POLICY = """
NORTHSTAR TECHNOLOGIES
IT SECURITY POLICY
Version 1.0

1. Password Requirements

All employee passwords must contain at least 14 characters.

Passwords must include uppercase letters, lowercase letters,
numbers, and special characters.

Passwords must be changed every 180 days.

Employees must never share their passwords with colleagues
or external parties.

2. Multi-Factor Authentication

Multi-factor authentication (MFA) is mandatory for all
company systems accessible outside the corporate network.

3. Data Classification

Company information is classified into three categories:

- Public: Information approved for public distribution.
- Internal: Information intended only for company employees.
- Confidential: Sensitive business, customer, or employee data.

Confidential information must only be accessible to
authorized employees.

4. Security Incidents

Suspected security incidents must be reported immediately
to the IT Security Team.

Employees must not attempt to investigate or resolve
major security incidents independently.

5. Backup Policy

Critical business data is backed up every 24 hours.

Backups are retained for 30 days.

The IT Operations Team performs monthly backup restoration tests.
"""


OPERATIONS_MANUAL = """
NORTHSTAR TECHNOLOGIES
OPERATIONS MANUAL
Version 1.0

1. Deployment Procedures

Production deployments are scheduled for Tuesdays and Thursdays
between 18:00 and 20:00 UTC.

All production deployments require approval from the
Engineering Team Lead.

A deployment must pass automated tests before production release.

2. Backup Operations

Critical business databases are backed up every 24 hours.

The backup process starts at 02:00 UTC.

Backup files are encrypted before being transferred to
the secondary storage environment.

The IT Operations Team verifies backup completion daily.

3. Incident Response

Critical production incidents must be acknowledged within
15 minutes.

High-priority incidents must be acknowledged within one hour.

The on-call engineer is responsible for initial incident
assessment and escalation.

4. System Monitoring

Production systems are monitored continuously.

Automated alerts are generated when CPU utilization exceeds
85 percent for more than five consecutive minutes.

The IT Operations Team reviews system health reports daily.

5. Support Responsibilities

The IT Operations Team manages infrastructure,
monitoring, and backup operations.

The Engineering Team manages application development,
code maintenance, and production deployments.

The IT Security Team manages security policies,
access control, and security incident coordination.
"""


def generate_pdf(content: str, output_path: Path) -> None:
    """Generate a PDF document containing the supplied text."""
    pdf = pymupdf.open()
    page = pdf.new_page()

    page.insert_textbox(
        pymupdf.Rect(50, 50, 550, 780),
        content,
        fontsize=10,
        fontname="helv",
        lineheight=1.5,
    )

    pdf.save(output_path)
    pdf.close()


def generate_txt(content: str, output_path: Path) -> None:
    """Generate a UTF-8 encoded text document."""
    output_path.write_text(content.strip(), encoding="utf-8")


def generate_docx(content: str, output_path: Path) -> None:
    """Generate a Word document containing the supplied text."""
    document = Document()

    for line in content.strip().splitlines():
        if line.strip():
            if line.isupper() and len(line) < 60:
                document.add_heading(line, level=1)
            else:
                document.add_paragraph(line)

    document.save(output_path)


def main() -> None:
    """Generate all sample documents."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    generate_pdf(
        EMPLOYEE_HANDBOOK,
        OUTPUT_DIR / "employee_handbook.pdf",
    )

    generate_txt(
        IT_SECURITY_POLICY,
        OUTPUT_DIR / "it_security_policy.txt",
    )

    generate_docx(
        OPERATIONS_MANUAL,
        OUTPUT_DIR / "operations_manual.docx",
    )

    print(f"Sample documents generated in: {OUTPUT_DIR.resolve()}")

    for file_path in sorted(OUTPUT_DIR.iterdir()):
        print(f"- {file_path.name} ({file_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
