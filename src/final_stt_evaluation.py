import csv
import json
import time
import unicodedata
from datetime import datetime
from pathlib import Path

from audio_recorder import AudioRecorder
from speech_to_text_v131 import SpeechToTextV131
from stt_candidate_selector import select_candidate
from stt_safety import LANGUAGE_HOTWORDS
from stt_safety_v13 import validate_transcription_v13

ROOT = Path(__file__).resolve().parents[1]

SESSION_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

REPORT_DIR = ROOT / "reports" / "stt" / SESSION_ID

MAX_ATTEMPTS = 3
DURATION = 8

TEST_CASES = [
    (
        "EN-001",
        "en",
        "When is my next installment due?",
        [["installment", "emi"], ["due"]],
    ),
    (
        "EN-002",
        "en",
        "Which documents are required for a gold loan?",
        [["documents"], ["gold loan"]],
    ),
    (
        "EN-003",
        "en",
        "How can I check my remaining loan balance?",
        [["loan balance"], ["check"]],
    ),
    ("HI-001", "hi", "मेरी अगली किस्त की तारीख क्या है?", [["किस्त", "ईएमआई"], ["तारीख"]]),
    (
        "HI-002",
        "hi",
        "पर्सनल लोन के लिए कौन से दस्तावेज चाहिए?",
        [["पर्सनल लोन", "personal loan"], ["दस्तावेज"]],
    ),
    ("HI-003", "hi", "मेरे लोन पर कितना ब्याज लगेगा?", [["लोन", "ऋण"], ["ब्याज"]]),
    ("BN-001", "bn", "আমার পরবর্তী কিস্তির তারিখ কত?", [["কিস্তি"], ["তারিখ"]]),
    (
        "BN-002",
        "bn",
        "গোল্ড লোনের জন্য কী কী নথি লাগবে?",
        [["গোল্ড লোন", "gold loan"], ["নথি"]],
    ),
    ("BN-003", "bn", "আমার ঋণের বাকি টাকা কত?", [["ঋণ", "লোন"], ["বাকি"]]),
]

CONFIGURATIONS = [
    {
        "name": "A_prompt_free_vad",
        "vad": True,
        "hotwords": False,
    },
    {
        "name": "B_hotwords_vad",
        "vad": True,
        "hotwords": True,
    },
    {
        "name": "C_prompt_free_no_vad",
        "vad": False,
        "hotwords": False,
    },
    {
        "name": "D_hotwords_no_vad",
        "vad": False,
        "hotwords": True,
    },
]


def normalize(text):

    text = unicodedata.normalize("NFKC", text).casefold()

    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)

    return " ".join(text.split())


def edit_distance(reference, prediction):

    previous = list(range(len(prediction) + 1))

    for i, ref in enumerate(reference, 1):
        current = [i]

        for j, pred in enumerate(prediction, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ref != pred),
                )
            )

        previous = current

    return previous[-1]


def calculate_metrics(reference, prediction, keywords):

    ref = normalize(reference)
    pred = normalize(prediction)

    ref_words = ref.split()
    pred_words = pred.split()

    word_errors = edit_distance(ref_words, pred_words)

    char_errors = edit_distance(list(ref), list(pred))

    wer = word_errors / max(len(ref_words), 1)
    cer = char_errors / max(len(ref), 1)

    padded_prediction = f" {pred} "

    matched_keywords = sum(
        any(f" {normalize(keyword)} " in padded_prediction for keyword in group)
        for group in keywords
    )

    return {
        "word_errors": word_errors,
        "reference_words": len(ref_words),
        "character_errors": char_errors,
        "reference_characters": len(ref),
        "wer": round(wer * 100, 2),
        "word_accuracy": round((1 - wer) * 100, 2),
        "cer": round(cer * 100, 2),
        "matched_keywords": matched_keywords,
        "total_keywords": len(keywords),
        "keyword_recognition": round(matched_keywords / len(keywords) * 100, 2),
        "exact_match": ref == pred,
    }


def record_verified_audio(recorder, test_id, reference):

    print("\nREFERENCE SENTENCE:")
    print(reference)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"\nRecording attempt {attempt}/{MAX_ATTEMPTS}")

        input("Press Enter when ready...")

        try:
            recording = recorder.record(duration=DURATION)

            path = recorder.save(
                recording,
                filename=(f"final_{SESSION_ID}_{test_id}_{attempt}.wav"),
            )

        except (ValueError, RuntimeError, OSError) as error:
            print(f"[REJECTED] {error}")
            continue

        confirmation = (
            input(
                "Did you speak the reference sentence completely and exactly? (y/n): "
            )
            .strip()
            .lower()
        )

        if confirmation == "y":
            return path

        print("Recording excluded from accuracy testing.")

    return None


def decode(engine, audio, language, config):

    hotwords = LANGUAGE_HOTWORDS.get(language) if config["hotwords"] else None

    start = time.perf_counter()

    segments, info = engine.model.transcribe(
        audio,
        language=language,
        task="transcribe",
        beam_size=5,
        temperature=0.0,
        vad_filter=config["vad"],
        vad_parameters={"min_silence_duration_ms": 500} if config["vad"] else None,
        condition_on_previous_text=False,
        initial_prompt=None,
        hotwords=hotwords,
        word_timestamps=False,
    )

    segment_data = []

    for segment in segments:
        if not segment.text.strip():
            continue

        segment_data.append(
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": segment.text.strip(),
                "avg_logprob": float(segment.avg_logprob),
                "no_speech_probability": float(segment.no_speech_prob),
                "compression_ratio": float(segment.compression_ratio),
            }
        )

    text = " ".join(segment["text"] for segment in segment_data)

    speech_duration = float(info.duration_after_vad)

    safety = validate_transcription_v13(
        text=text,
        language=language,
        segments=segment_data,
        duration_after_vad=speech_duration,
        initial_prompt=None,
        hotwords=hotwords,
    )

    elapsed = time.perf_counter() - start

    return {
        "configuration": config["name"],
        "mode": ("hotwords_only" if config["hotwords"] else "prompt_free"),
        "text": text,
        "accepted": safety["passed"],
        "safety": safety,
        "reason": safety["reason"],
        "processing_time": round(elapsed, 4),
        "duration_after_vad": speech_duration,
        "segments": segment_data,
    }


def summarize(rows):

    if not rows:
        return {}

    total = len(rows)

    accepted = [row for row in rows if row["accepted"]]

    exact = sum(row["exact_match"] for row in rows)

    wer = sum(row["word_errors"] for row in rows) / max(
        sum(row["reference_words"] for row in rows), 1
    )

    cer = sum(row["character_errors"] for row in rows) / max(
        sum(row["reference_characters"] for row in rows), 1
    )

    keyword_rate = sum(row["matched_keywords"] for row in rows) / max(
        sum(row["total_keywords"] for row in rows), 1
    )

    return {
        "tests": total,
        "word_error_rate": round(wer * 100, 2),
        "word_accuracy": round((1 - wer) * 100, 2),
        "character_error_rate": round(cer * 100, 2),
        "keyword_recognition_rate": round(keyword_rate * 100, 2),
        "exact_match_rate": round(exact / total * 100, 2),
        "accepted": len(accepted),
        "rejected": total - len(accepted),
        "acceptance_rate": round(len(accepted) / total * 100, 2),
        "accepted_exact_match_rate": (
            round(sum(row["exact_match"] for row in accepted) / len(accepted) * 100, 2)
            if accepted
            else None
        ),
        "correct_and_accepted_rate": round(
            sum(row["exact_match"] for row in accepted) / total * 100, 2
        ),
        "average_processing_time": round(
            sum(row["processing_time"] for row in rows) / total, 4
        ),
        "average_real_time_factor": round(sum(row["rtf"] for row in rows) / total, 4),
    }


def main():

    print("=" * 70)
    print("FINVOICE AI - FINAL STT EVALUATION")
    print("=" * 70)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    recorder = AudioRecorder()
    engine = SpeechToTextV131()

    rows = []
    diagnostics = []
    skipped = []
    failures = []
    dual_results = []
    language_results = []

    for test_id, language, reference, keywords in TEST_CASES:
        print("\n" + "=" * 70)
        print(f"TEST: {test_id} | LANGUAGE: {language}")
        print("=" * 70)

        path = record_verified_audio(recorder, test_id, reference)

        if path is None:
            skipped.append(test_id)
            continue

        audio, metadata = engine.validate_audio(path)
        audio = engine.normalize_audio(audio)

        duration = metadata["duration"]

        # Independent automatic language detection.
        try:
            start = time.perf_counter()

            detection = engine.detect_language(audio)

            detected_language = detection["language"]

            language_results.append(
                {
                    "test_id": test_id,
                    "expected": language,
                    "detected": detected_language,
                    "correct": detected_language == language,
                    "probability": detection["language_probability"],
                    "processing_time": round(time.perf_counter() - start, 4),
                }
            )

        except (RuntimeError, ValueError, OSError) as error:
            failures.append(
                {
                    "test_id": test_id,
                    "configuration": "language_detection",
                    "error": str(error),
                }
            )

        candidates = {}

        for config in CONFIGURATIONS:
            try:
                result = decode(engine, audio, language, config)

            except (RuntimeError, ValueError, OSError) as error:
                failures.append(
                    {
                        "test_id": test_id,
                        "configuration": config["name"],
                        "error": str(error),
                    }
                )

                continue

            candidates[config["name"]] = result

            metrics = calculate_metrics(reference, result["text"], keywords)

            row = {
                "test_id": test_id,
                "language": language,
                "configuration": config["name"],
                "reference": reference,
                "prediction": result["text"],
                "accepted": result["accepted"],
                "reason": result["reason"],
                "processing_time": result["processing_time"],
                "rtf": round(result["processing_time"] / duration, 4),
                "speech_duration": result["duration_after_vad"],
                **metrics,
            }

            rows.append(row)

            diagnostics.append(
                {
                    "test_id": test_id,
                    "audio_path": str(path),
                    **result,
                }
            )

            print(f"\n{config['name']}")
            print(f"Prediction: {result['text']}")
            print(f"WER: {metrics['wer']}%")
            print(f"CER: {metrics['cer']}%")
            print(f"Accepted: {result['accepted']}")
            print(f"RTF: {row['rtf']}")

        # Compare dual-pass VAD and no-VAD policies.

        pairs = [
            (
                "dual_pass_vad",
                "A_prompt_free_vad",
                "B_hotwords_vad",
            ),
            (
                "dual_pass_no_vad",
                "C_prompt_free_no_vad",
                "D_hotwords_no_vad",
            ),
        ]

        for name, first, second in pairs:
            if first not in candidates:
                continue

            if second not in candidates:
                continue

            a = candidates[first]
            b = candidates[second]

            selection = select_candidate(a, b)

            selected = selection["selected_candidate"]

            text = selected["text"] if selection["accepted"] and selected else ""

            elapsed = a["processing_time"] + b["processing_time"]

            dual_results.append(
                {
                    "test_id": test_id,
                    "language": language,
                    "configuration": name,
                    "reference": reference,
                    "prediction": text,
                    "accepted": selection["accepted"],
                    "reason": selection["reason"],
                    "exact_match": (normalize(text) == normalize(reference)),
                    "processing_time": round(elapsed, 4),
                    "rtf": round(elapsed / duration, 4),
                }
            )

    summary = {}

    for config in CONFIGURATIONS:
        name = config["name"]

        config_rows = [row for row in rows if row["configuration"] == name]

        summary[name] = {
            "overall": summarize(config_rows),
            "language_wise": {
                language: summarize(
                    [row for row in config_rows if row["language"] == language]
                )
                for language in ("en", "hi", "bn")
            },
        }

    dual_summary = {}

    for name in ("dual_pass_vad", "dual_pass_no_vad"):
        group = [row for row in dual_results if row["configuration"] == name]

        if not group:
            continue

        accepted = [row for row in group if row["accepted"]]

        correct = sum(row["exact_match"] for row in accepted)

        dual_summary[name] = {
            "tests": len(group),
            "accepted": len(accepted),
            "acceptance_rate": round(len(accepted) / len(group) * 100, 2),
            "accepted_exact_match_rate": (
                round(correct / len(accepted) * 100, 2) if accepted else None
            ),
            "correct_and_accepted_rate": round(correct / len(group) * 100, 2),
            "average_real_time_factor": round(
                sum(row["rtf"] for row in group) / len(group), 4
            ),
        }

    report = {
        "session_id": SESSION_ID,
        "planned_recordings": len(TEST_CASES),
        "planned_decoding_evaluations": (len(TEST_CASES) * len(CONFIGURATIONS)),
        "completed_decoding_evaluations": len(rows),
        "skipped_recordings": skipped,
        "failures": failures,
        "configuration_summary": summary,
        "dual_pass_summary": dual_summary,
        "language_detection": {
            "tests": len(language_results),
            "accuracy": (
                round(
                    sum(row["correct"] for row in language_results)
                    / len(language_results)
                    * 100,
                    2,
                )
                if language_results
                else None
            ),
            "results": language_results,
        },
        "decoding_results": rows,
        "dual_pass_results": dual_results,
        "diagnostics": diagnostics,
    }

    json_path = REPORT_DIR / "final_stt_evaluation.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4,
        )

    if rows:
        csv_path = REPORT_DIR / "final_stt_results.csv"

        with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))

            writer.writeheader()
            writer.writerows(rows)

    print("\n" + "=" * 70)
    print("FINAL CONFIGURATION COMPARISON")
    print("=" * 70)

    for name, result in summary.items():
        print(f"\n{name}")

        for key, value in result["overall"].items():
            print(f"{key}: {value}")

    print("\nDUAL-PASS POLICY COMPARISON")

    for name, result in dual_summary.items():
        print(f"\n{name}")

        for key, value in result.items():
            print(f"{key}: {value}")

    print("\nAUTOMATIC LANGUAGE DETECTION")
    print(report["language_detection"]["accuracy"])

    print(f"\nCompleted evaluations: {len(rows)}/36")

    print(f"Skipped recordings: {len(skipped)}")
    print(f"Failed operations: {len(failures)}")
    print(f"Report directory: {REPORT_DIR}")


if __name__ == "__main__":
    main()
