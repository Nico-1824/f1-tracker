# Email handling functions
import smtplib
import dotenv
import os

dotenv.load_dotenv()

def send_new_pred_email(emails, message):
    EMAIL = "youareskills@gmail.com"
    server = smtplib.SMTP("smtp.gmail.com", 587)
    server.starttls()
    server.login(EMAIL, os.getenv("GMAIL_APP_PASSWORD"))

    for email in emails:
        server.sendmail(EMAIL, email, message)

    server.quit()