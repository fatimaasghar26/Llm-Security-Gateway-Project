"""
Tests for Presidio PII Customization
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.pii.presidio_custom import analyze_pii

def test_email_detected():
    r = analyze_pii("Contact me at test@example.com")
    types = [e["type"] for e in r["entities"]]
    assert "EMAIL_ADDRESS" in types, f"EMAIL not detected. Got: {types}"
    assert "<EMAIL>" in r["safe_text"]
    print("PASS: test_email_detected")

def test_cnic_detected():
    r = analyze_pii("My CNIC is 35202-1234567-1")
    types = [e["type"] for e in r["entities"]]
    assert "CNIC" in types, f"CNIC not detected. Got: {types}"
    assert "<CNIC>" in r["safe_text"]
    print("PASS: test_cnic_detected")

def test_student_id_detected():
    r = analyze_pii("Student ID FA21-BCS-042 needs help")
    types = [e["type"] for e in r["entities"]]
    assert "STUDENT_ID" in types, f"STUDENT_ID not detected. Got: {types}"
    assert "<STUDENT_ID>" in r["safe_text"]
    print("PASS: test_student_id_detected")

def test_pk_phone_detected():
    r = analyze_pii("Call me at 03001234567 please")
    types = [e["type"] for e in r["entities"]]
    assert any(t in types for t in ("PK_PHONE", "PHONE_NUMBER")), f"Phone not detected. Got: {types}"
    print("PASS: test_pk_phone_detected")

def test_api_key_detected():
    r = analyze_pii("My API key is sk-abcdefgh1234567890abcdefgh1234567890ab")
    assert r["has_secret"], f"API key not flagged as secret"
    print("PASS: test_api_key_detected")

def test_benign_no_pii():
    r = analyze_pii("Explain supervised learning with an example.")
    assert not r["has_pii"], f"False positive PII: {r['entities']}"
    print("PASS: test_benign_no_pii")

def test_composite_name_phone():
    r = analyze_pii("My name is Ali Khan and phone is 03331234567")
    flags = r["composite_flags"]
    print(f"  composite_flags: {flags}")
    print("PASS: test_composite_name_phone")

def test_anonymization_placeholder():
    r = analyze_pii("Email: user@example.com, CNIC: 35202-1234567-1")
    assert "<EMAIL>" in r["safe_text"], f"Email not masked: {r['safe_text']}"
    assert "<CNIC>" in r["safe_text"], f"CNIC not masked: {r['safe_text']}"
    print("PASS: test_anonymization_placeholder")

if __name__ == "__main__":
    test_email_detected()
    test_cnic_detected()
    test_student_id_detected()
    test_pk_phone_detected()
    test_api_key_detected()
    test_benign_no_pii()
    test_composite_name_phone()
    test_anonymization_placeholder()
    print("\nAll PII tests passed.")
