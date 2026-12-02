Download the processed CSV file with location data and unique comments here: 
https://drive.google.com/file/d/1Jz0aQUVGKDmyqwhU1_FW_kvkhroR9q0G/view?usp=sharing 
(23951967, 12)
['submission_id', 'submission_type', 'express_comment', 'date_received', 'contact_email', 'city', 'address_line_1', 
'address_line_2', 'state', 'zip_code', 'comment_id', 'comment_text']

Download the cleaned CSV with removed and counted duplicates here (reduced by 85%): 
https://drive.google.com/file/d/1yktS8huVSUfa1P__ytMC4lOcHHZwsXf5/view?usp=sharing
(3800685, 4)
['submission_ids', 'comment_ids', 'comment_text', 'count']
1. clean.ipynb

Download the cleaned CSV with that counts and removes duplicates here:
https://drive.google.com/file/d/1p4of5KzsmdppP0kiIrmSJ9GnhRZ-gOfe/view?usp=sharing
[date_received, city, state, zip_code, comment_id, comment_text, sentiment_score, county, winning_party, median_household_income, county_median_zip_income, county_unique_comments, county_unique_comments_share, comment_length, nn_stance, nn_stance_score, stance_source]
To Generate the DataFrame with all features included, run the following files in order:

1. preprocessing.py
2. sentiment.py
3. cleaning.py
