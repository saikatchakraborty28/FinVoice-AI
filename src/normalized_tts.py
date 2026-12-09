from financial_text_normalizer import normalize_financial_text
from text_to_speech import TextToSpeech

VERSION = "1.1"


class NormalizedTextToSpeech(TextToSpeech):
    """
    Extend the approved TTS engine with financial normalization.

    The parent class receives the original response and performs
    its existing privacy checks before selecting a speech backend.

    Normalization occurs only inside the selected speech backend.
    """

    @staticmethod
    def prepare_speech(text, language):
        return normalize_financial_text(text, language)

    def synthesize_neural(self, text, language, path):
        spoken_text = self.prepare_speech(text, language)

        return super().synthesize_neural(
            spoken_text,
            language,
            path,
        )

    def synthesize_offline(self, text, language, path):
        spoken_text = self.prepare_speech(text, language)

        return super().synthesize_offline(
            spoken_text,
            language,
            path,
        )


PUBLIC_DEMO_SAMPLES = {
    "en": (
        "For this example, the EMI is ₹4,707.35. "
        "The annual interest rate is 12.5%. "
        "The loan tenure is 24 months."
    ),
    "hi": (
        "इस उदाहरण में EMI ₹4,707.35 है। वार्षिक ब्याज दर 12.5% है। ऋण की अवधि 24 महीने है।"
    ),
    "bn": ("এই উদাহরণে EMI ₹4,707.35। বার্ষিক সুদের হার 12.5%। ঋণের মেয়াদ 24 মাস।"),
}


def main():
    print("=" * 65)
    print("FINVOICE AI - NORMALIZED TTS V1.1")
    print("=" * 65)

    tts = NormalizedTextToSpeech(
        allow_online=True,
        public_texts=PUBLIC_DEMO_SAMPLES.values(),
    )

    for language, original in PUBLIC_DEMO_SAMPLES.items():
        print(f"\nLANGUAGE: {language}")
        print(f"ORIGINAL RESPONSE: {original}")

        normalized = tts.prepare_speech(
            original,
            language,
        )

        print(f"NORMALIZED SPEECH: {normalized}")

        # Keep the original response for the privacy check.
        result = tts.speak(original, language)

        print(f"TTS RESULT: {result}")

    print("\nNORMALIZED TTS DEMONSTRATION COMPLETED")


if __name__ == "__main__":
    main()
