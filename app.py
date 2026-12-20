import streamlit as st
import plotly.express as px
import pandas as pd
import joblib
from engine import ROOT, FIELDS, ACTIONS, assign

st.set_page_config(page_title='SmartCart | Customer segments',layout='wide')
st.caption('SMARTCART   /   RETAIL ANALYTICS')
st.title('Customer segments')
s = pd.read_csv(ROOT/'segments.csv').sort_values('Spending',ascending=False)
bundle = joblib.load(ROOT/'pipeline.joblib')
n = s.Customers.sum()
total = s.Total.sum()
top = s.iloc[0]
st.write(f'{top.Segment} represent {top.Customers/n:.1%} of customers and account for {top.Total/total:.1%} of recorded spending.')
a,b,c,d = st.columns(4)
a.metric('Customers',f'{n:,}')
b.metric('Total spending',f'{total:,}')
c.metric('Mean spending',f'{total/n:,.1f}')
d.metric('Campaign response',f'{(s.Response*s.Customers).sum()/n:.1%}')
overview,one,batch,method = st.tabs(['Overview','One customer','Batch CSV','Model comparison'])
colors = ['#087E83','#D77A32','#6366B2']
with overview:
    left,right = st.columns(2)
    for col,metric,title in [(left,'Customers','Customer count'),(right,'Total','Total spending')]:
        fig = px.bar(s,x='Segment',y=metric,color='Segment',text_auto=',.0f',
                     color_discrete_sequence=colors,title=title)
        fig.update_layout(showlegend=False,height=320,xaxis_title='',yaxis_title='',margin=dict(t=55,b=10))
        col.plotly_chart(fig,width='stretch')
    st.subheader('Average behavior per customer')
    table = s.set_index('Segment')[FIELDS+['Response']].copy()
    table['Response %'] = 100*table.pop('Response')
    st.dataframe(table.round(2),width='stretch')
    st.caption('Recency measures days since last purchase. Frequency counts web, store and catalog purchases. Deals can overlap those purchases. Visits are monthly web visits. Spending is in dataset units.')
    choice = st.selectbox('Choose a segment to plan a campaign',s.Segment.tolist())
    st.info(ACTIONS[choice]+' Randomly assign a control group and compare profit per customer.')
    st.caption('Historical response is descriptive. No campaign lift has been measured.')
with one:
    st.subheader('Try a fictional customer')
    with st.form('customer'):
        cols = st.columns(3)
        row = {}
        for i,(key,label,value) in enumerate(zip(FIELDS,['Days since last purchase','Total purchases','Total spending','Deal purchases','Monthly web visits'],[30,16,680.0,6,7])):
            row[key] = cols[i%3].number_input(label,min_value=type(value)(0),value=value)
        run = st.form_submit_button('Find segment',type='primary')
    if run:
        result = assign(pd.DataFrame([row]),bundle).iloc[0]
        st.success(result.Segment)
        st.write(result.Experiment)
with batch:
    st.subheader('Segment a customer list')
    st.write('Use the five template columns or the original SmartCart format. Use anonymous data only. Row numbers preserve input order.')
    st.download_button('Download example CSV',(ROOT/'example.csv').read_bytes(),'example.csv','text/csv')
    f = st.file_uploader('Upload a CSV with up to 10,000 rows',type='csv')
    if f:
        try:
            source = pd.read_csv(f,nrows=10001)
            if len(source)>10000:
                raise ValueError('Split the file into batches of 10,000 rows or fewer.')
            out = assign(source,bundle)
            out.insert(0,'Row',range(1,len(out)+1))
            st.dataframe(out,width='stretch')
            st.download_button('Download segments',out.to_csv(index=False),'segments_export.csv','text/csv')
        except (ValueError,UnicodeError) as error:
            st.error(str(error))
with method:
    st.subheader('How many groups are useful?')
    st.write('Standardization and PCA retained 96.8% of variance in four components. Three clusters separate deal buyers from other customers. Two clusters scored nearly as well. Scores measure separation, not accuracy.')
    r = pd.read_csv(ROOT/'comparison.csv')
    space = st.radio('Feature space',['PCA 95%','PCA 90%','Full'],horizontal=True)
    cut = r[r.Space==space]
    st.plotly_chart(px.line(cut,x='K',y='Silhouette',color='Model',markers=True,color_discrete_sequence=colors),width='stretch')
    st.caption('Higher silhouette and Calinski–Harabasz (CH) are better. Lower Davies–Bouldin (DB) is better. Compare within the same feature space.')
    st.dataframe(cut.sort_values('Silhouette',ascending=False).round(4),hide_index=True,width='stretch')
