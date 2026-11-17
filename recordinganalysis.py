"""
1. System gets input from CTAT on next words
2. System analyzes formants and frequencies from sample audio to identify pronunciation cues
3. Student presses "record" button to begin recording word series
3a. Time stamp starts
3b. When a student clicks "next" that time is recorded (0 -> first next = how long pronunciation took)
4. System collects series of words. Separates words based on "next" click
5. System compares student frequencies and formants to sample audio measures
5a. Including pronunciation time (handling first formant onset time)
6. Pass within a certain margin of errors
7. Feedback has similarity score + student recording + sample recording
"""