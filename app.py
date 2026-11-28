import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Transaction Monitor', layout='wide')

# ---- load the trained model (made in the Colab notebook) ----
bundle = joblib.load('model.joblib')
model = bundle['model']
history_scores = bundle['history_scores']
features = bundle['features']


def score(amount, typical, last_hour, gap, age):
    """Turn one transaction into the five features and return its anomaly score."""
    row = pd.DataFrame([{
        'log_amount': np.log1p(amount),
        'amount_ratio': amount / typical,
        'transactions_last_hour': last_hour,
        'log_gap': np.log1p(gap),
        'log_age': np.log1p(age),
    }])[features]
    return -model.score_samples(row)[0]


# ---- check inputs before scoring ----
def validate_transaction(amount, typical, last_hour, gap, age):
    try:
        values = [float(v) for v in (amount, typical, last_hour, gap, age)]
    except (ValueError, TypeError, OverflowError):
        return 'Transaction inputs must be numeric.'
    if not np.isfinite(values).all():
        return 'Transaction inputs must be present and finite.'
    amount, typical, last_hour, gap, age = values
    if amount <= 0:
        return 'Amount must be greater than zero.'
    if typical <= 0:
        return "Customer's typical amount must be greater than zero."
    if last_hour < 0 or not last_hour.is_integer():
        return 'Transaction count must be a non-negative whole number.'
    if gap < 0:
        return 'Minutes since previous transaction cannot be negative.'
    if age < 0 or not age.is_integer():
        return 'Account age must be a non-negative whole number.'
    return None


not_flagged = ('Below the review cutoff does not mean the transaction is legitimate. '
               'Continue normal financial controls and investigate other warning signs.')
review = ('Verify the transaction and its supporting information. '
          'An unusual score is not proof of fraud.')
correction = 'Correct the source record and resubmit it for scoring.'


# ---- sidebar: the review budget ----
st.title('Transaction Monitor')
st.write('Each new transaction is scored by Isolation Forest. '
         'If the score is above the cutoff, it goes to review.')

pct = st.sidebar.slider('Send this share of transactions to review (%)', 1, 10, 4)
cutoff = np.percentile(history_scores, 100 - pct)
st.sidebar.write(f'Score cutoff: **{cutoff:.3f}**')
st.sidebar.caption('The cutoff is set from past transactions: '
                   'a transaction scoring above it is more unusual than the top '
                   f'{pct}% of history.')

tab1, tab2 = st.tabs(['Check one transaction', 'Live stream'])

# ---- tab 1: type in one transaction ----
with tab1:
    c1, c2 = st.columns(2)
    amount = c1.number_input('Amount ($)', min_value=1.0, value=60.0)
    typical = c1.number_input("Customer's typical amount ($)", min_value=1.0, value=50.0)
    last_hour = c1.number_input('Transactions in the last hour', min_value=0, value=1)
    gap = c2.number_input('Minutes since previous transaction', min_value=0.0, value=120.0)
    age = c2.number_input('Account age (days)', min_value=0, value=700)

    if st.button('Score this transaction'):
        problem = validate_transaction(amount, typical, last_hour, gap, age)
        if problem:
            st.warning(f'NOT SCORED: {problem} {correction}')
        else:
            s = score(amount, typical, last_hour, gap, age)
            if s > cutoff:
                st.error(f'REVIEW  (score {s:.3f}, cutoff {cutoff:.3f})')
                st.caption(review)
            else:
                st.info(f'NOT FLAGGED  (score {s:.3f}, cutoff {cutoff:.3f})')
                st.caption(not_flagged)
            share = (history_scores < s).mean() * 100
            st.write(f'This is more unusual than {share:.0f}% of past transactions.')

# ---- tab 2: transactions arriving one by one ----
with tab2:
    st.write('Press the button. The app receives the new transactions one at a time '
             'and scores each one as it arrives.')
    st.caption(not_flagged + ' ' + review)
    test = st.checkbox('Test invalid data: set VA-0000 typical amount to zero')
    speed = st.select_slider('Speed', options=['Slow', 'Medium', 'Fast'], value='Medium')
    pause = {'Slow': 0.5, 'Medium': 0.15, 'Fast': 0.02}[speed]

    if st.button('Start the stream'):
        stream = pd.read_csv('new_transactions.csv')
        if test:
            stream.loc[stream['transaction_id'] == 'VA-0000', 'customer_typical_amount'] = 0
            st.warning('Synthetic test active: VA-0000 has a zero typical amount.')
        box = st.empty()
        counts = st.empty()
        st.subheader('Sent to review')
        table = st.empty()
        flagged = []
        st.subheader('Not scored: records to correct')
        invalid_table = st.empty()
        invalid = []
        scored = 0

        for i, r in stream.iterrows():
            values = [r['amount'], r['customer_typical_amount'],
                      r['transactions_last_hour'], r['minutes_since_previous'],
                      r['account_age_days']]
            problem = validate_transaction(*values)
            if not problem:
                try:
                    s = score(*[float(v) for v in values])
                    if not np.isfinite(s):
                        problem = 'The score is not finite.'
                except (ValueError, TypeError, ArithmeticError):
                    problem = 'The transaction could not be scored reliably.'
            if problem:
                invalid.append({'id': r['transaction_id'], 'problem': problem,
                                'next step': correction})
                box.warning(f"{r['transaction_id']}: NOT SCORED. {problem} {correction}")
                invalid_table.dataframe(pd.DataFrame(invalid), hide_index=True)
                counts.write(f'Received **{i + 1}** of {len(stream)}. Scored: **{scored}**. '
                             f'Sent to review: **{len(flagged)}**. Not scored: **{len(invalid)}**.')
                time.sleep(pause)
                continue
            scored += 1
            if s > cutoff:
                flagged.append({'id': r['transaction_id'], 'amount': r['amount'],
                                'typical': r['customer_typical_amount'],
                                'last_hour': r['transactions_last_hour'],
                                'score': round(s, 3)})
                box.error(f"{r['transaction_id']}: ${r['amount']:.2f}  ->  REVIEW (score {s:.3f})")
            else:
                box.info(f"{r['transaction_id']}: ${r['amount']:.2f}  ->  NOT FLAGGED (score {s:.3f})")
            counts.write(f'Received **{i + 1}** of {len(stream)}. Scored: **{scored}**. '
                         f'Sent to review: **{len(flagged)}**. Not scored: **{len(invalid)}**.')
            if flagged:
                table.dataframe(pd.DataFrame(flagged), hide_index=True)
            time.sleep(pause)

        # at the end, look at the answer key
        if invalid:
            st.warning(f'Stream finished with {len(invalid)} unscored transactions. '
                       f'{scored} of {len(stream)} were scored. {correction}')
        else:
            st.info(f'Stream finished. All {scored} transactions were scored.')
        if 'needs_review' in stream.columns:
            answer = stream.set_index('transaction_id')['needs_review']
            hits = sum(answer[f['id']] for f in flagged)
            st.write(f'{len(flagged)} transactions were sent to review, '
                     f'and {hits} of them really needed review. '
                     f'In total, {answer.sum()} transactions needed review in the supplied data.')
        else:
            st.info('No answer key supplied. Review outcomes cannot be verified.')
