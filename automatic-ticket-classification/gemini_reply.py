from google import genai

def generate_reply(ticket_text, predicted_queue, api_key):

    client = genai.Client(api_key=api_key)

    prompt = f"""
    A customer submitted the following support ticket:
    "{ticket_text}"

    The issue belongs to the {predicted_queue} department.

    Generate a polite and professional acknowledgment message.
    """

    response = client.models.generate_content(
        model="gemini-1.5-pro",
        contents=prompt,
    )

    return response.text