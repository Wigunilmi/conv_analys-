from cqa.pii import mask_conversation_pii, mask_pii


def test_mask_pii_phones_kz_ru():
    assert mask_pii("Позвоните на +7 701 123 45 67 или 8 (777) 555-35-35.") == (
        "Позвоните на [PHONE] или [PHONE]."
    )
    assert mask_pii("Тел: +77011234567, запасной 87059876543") == (
        "Тел: [PHONE], запасной [PHONE]"
    )


def test_mask_pii_iin_card_email():
    assert mask_pii("ИИН: 990101300123") == "ИИН: [IIN]"
    assert mask_pii("Карта 4400 4301 1234 5678 или 5169-4900-1122-3344") == (
        "Карта [CARD] или [CARD]"
    )
    assert mask_pii("Без пробелов: 4400430112345678") == "Без пробелов: [CARD]"
    assert mask_pii("Пишите на user.name+1@example.kz") == "Пишите на [EMAIL]"


def test_mask_pii_preserves_regular_text():
    text = "Обращение №12345 поступило в 10:30, сумма 5000 тенге."
    assert mask_pii(text) == text


def test_mask_conversation_pii_does_not_mutate_original():
    original = {
        "conversation_id": "conv-1",
        "channel": "agent chat",
        "transcript": [
            {"speaker": "client", "text": "Мой номер +7 701 111 22 33, email test@mail.kz"},
            {"speaker": "operator", "text": "Принято, спасибо!"},
        ],
    }
    masked = mask_conversation_pii(original)
    assert masked["transcript"][0]["text"] == "Мой номер [PHONE], email [EMAIL]"
    assert masked["transcript"][1]["text"] == "Принято, спасибо!"
    assert "+7 701 111 22 33" in original["transcript"][0]["text"]
