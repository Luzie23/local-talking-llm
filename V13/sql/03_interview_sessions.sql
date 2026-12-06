-- Show interview sessions and the number of answer turns saved for each.
SELECT
    s.id AS session_id,
    s.guide_id,
    s.guide_version,
    s.status,
    s.started_at,
    s.ended_at,
    COUNT(t.id) AS saved_answer_turns
FROM public.interview_sessions AS s
LEFT JOIN public.participant_turns AS t ON t.session_id = s.id
GROUP BY s.id
ORDER BY s.started_at DESC, s.id DESC
LIMIT 20;
