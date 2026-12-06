-- Show the latest saved participant answers with their questions.
SELECT
    recorded_at,
    session_id,
    item_id,
    turn_number,
    question_text,
    participant_response
FROM public.participant_turns
ORDER BY recorded_at DESC, id DESC
LIMIT 20;
