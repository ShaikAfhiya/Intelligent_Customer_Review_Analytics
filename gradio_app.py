
import gradio as gr
import requests

API_URL = "http://127.0.0.1:8000/analyze"


def analyze_review(review):

    if not review or not review.strip():
        return {"error": "Please enter a customer review."}

    try:
        response = requests.post(
            API_URL,
            json={"review": review},
            timeout=120
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.ConnectionError:
        return {
            "error": "Cannot connect to FastAPI. Please start the backend first."
        }

    except requests.exceptions.Timeout:
        return {
            "error": "Request timed out. Please try again."
        }

    except requests.exceptions.HTTPError:
        try:
            return {"error": response.json()}
        except ValueError:
            return {"error": response.text}

    except Exception as e:
        return {"error": str(e)}


with gr.Blocks(title="Customer Review Intelligence") as demo:

    gr.Markdown(
        """
        # AI-Powered Customer Review Intelligence

        Analyse customer reviews using Machine Learning,
        NLP and Generative AI.
        """
    )

    review_input = gr.Textbox(
        label="Enter Customer Review",
        placeholder="Example: My product stopped working after two days...",
        lines=5
    )

    analyze_button = gr.Button(
        "Analyse Review",
        variant="primary"
    )

    result_output = gr.JSON(
        label="Customer Review Analysis"
    )

    analyze_button.click(
        fn=analyze_review,
        inputs=review_input,
        outputs=result_output
    )

    gr.Examples(
        examples=[
            ["The product quality is excellent. I am very happy."],
            ["My product stopped working after two days. I want a refund."],
            ["The delivery was okay, but the packaging was damaged."]
        ],
        inputs=review_input
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860
    )
