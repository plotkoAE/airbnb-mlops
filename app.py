from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title='Прогнозы Airbnb · Лондон', layout='wide')

EXAMPLES = Path(__file__).parent / 'examples'
BLUE = '#5268C7'
TEAL = '#009C89'


def read_prices(file, name):
    try:
        df = pd.read_csv(file, skip_blank_lines=False)
    except (OSError, ValueError):
        st.error(f'{name} — не удалось прочитать CSV. Проверьте файл и кодировку UTF-8')
        st.stop()

    if 'prediction' not in df.columns or df.empty:
        st.error(f'{name} — нужна колонка prediction хотя бы с одним прогнозом')
        st.stop()

    prices = pd.to_numeric(df['prediction'], errors='coerce')
    invalid = ~np.isfinite(prices) | (prices < 0)
    if invalid.any() or pd.api.types.is_bool_dtype(prices):
        st.error(f'{name} — проверьте prediction. Нужны числа от нуля без пропусков')
        st.stop()
    return prices


def shares(prices, limits):
    groups = pd.cut(prices, bins=limits, include_lowest=True)
    return groups.value_counts(normalize=True, sort=False).to_numpy() * 100


def compare(base, current, limits, labels):
    table = pd.DataFrame({
        'Цена': labels,
        'Базовая': shares(base, limits),
        'Новая': shares(current, limits),
    })
    table['Изменение'] = table['Новая'] - table['Базовая']
    return table


def statistics(prices):
    return [len(prices), prices.mean(), prices.median(), prices.quantile(0.9)]


def format_value(value, count=False, delta=False):
    sign = '+' if delta and value > 0 else ''
    number = f'{value:,.0f}' if count else f'{value:,.2f}'
    number = number.replace(',', ' ').replace('.', ',')
    return sign + number + ('' if count else ' £')


with st.sidebar:
    st.header('Выборки')
    source = st.radio('Источник данных', ['Пример Airbnb', 'Свои CSV'])
    if source == 'Пример Airbnb':
        first = EXAMPLES / 'baseline.csv'
        second = EXAMPLES / 'new.csv'
        st.markdown('**Базовая**  \n19 июня 2026')
        st.markdown('**Новая**  \n17 сентября 2026')
    else:
        first = st.file_uploader('Базовая выборка', type='csv')
        second = st.file_uploader('Новая выборка', type='csv')
        st.caption('Нужна колонка prediction с прогнозом цены в фунтах.')
    st.divider()

st.caption('AIRBNB   /   ЛОНДОН ' if source == 'Пример Airbnb' else 'СРАВНЕНИЕ ВЫБОРОК   /   GBP ЗА НОЧЬ')
st.title('Как изменились прогнозы цен')
if first is None or second is None:
    st.info('Загрузите обе выборки на боковой панели или выберите пример Airbnb.')
    st.stop()

base = read_prices(first, 'Базовая выборка')
current = read_prices(second, 'Новая выборка')
period = 'Сентябрь 2026 по сравнению с июнем 2026' if source == 'Пример Airbnb' else 'Новая выборка по сравнению с базовой'
st.write(period)

names = ['Объявления', 'Средняя цена', 'Медиана', '90-й перцентиль']
before = statistics(base)
after = statistics(current)
for i, col in enumerate(st.columns(4)):
    col.metric(names[i], format_value(after[i], i == 0),
               format_value(after[i] - before[i], i == 0, delta=True),
               delta_color='off', border=True)

step = 100
edges = list(range(0, 501, step))
labels = [f'{a}–{b}' for a, b in zip(edges, edges[1:])] + ['>500']
distribution = compare(base, current, edges + [np.inf], labels)
long = distribution.melt(id_vars='Цена', value_vars=['Базовая', 'Новая'],
                         var_name='Выборка', value_name='Доля')

segments = ['До 100', '100–200', '200–500', '500–1 000', 'Выше 1 000']
changes = compare(base, current, [0, 100, 200, 500, 1000, np.inf], segments)

left, right = st.columns([3, 2])
with left.container(border=True):
    st.subheader('Распределение цен')
    st.caption('Доля объявлений в каждом интервале, %')
    bars = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X('Цена:N', sort=labels, title='Цена за ночь, £',
                axis=alt.Axis(labelAngle=-45, labelOverlap=False)),
        xOffset=alt.XOffset('Выборка:N'),
        y=alt.Y('Доля:Q', title=None),
        color=alt.Color('Выборка:N', title=None, legend=alt.Legend(orient='top'),
                        scale=alt.Scale(domain=['Базовая', 'Новая'], range=[BLUE, TEAL])),
        tooltip=['Цена:N', 'Выборка:N', alt.Tooltip('Доля:Q', title='Доля, %', format='.2f')],
    )
    st.altair_chart(bars.properties(height=270), use_container_width=True)

with right.container(border=True):
    st.subheader('Изменение долей')
    st.caption('Новая выборка минус базовая, п. п.')
    limit = max(changes['Изменение'].abs().max() * 1.5, 0.1)
    chart = alt.Chart(changes).encode(
        y=alt.Y('Цена:N', sort=segments, title=None),
        x=alt.X('Изменение:Q', title='Изменение, п. п.', scale=alt.Scale(domain=[-limit, limit])),
        tooltip=['Цена:N', alt.Tooltip('Изменение:Q', title='Разница, п. п.', format='+.2f')],
    )
    positive = alt.datum['Изменение'] >= 0
    bars = chart.mark_bar(size=22).encode(color=alt.condition(positive, alt.value(TEAL), alt.value(BLUE)))
    zero = alt.Chart(pd.DataFrame({'zero': [0]})).mark_rule(color='#94A3B8').encode(x='zero:Q')
    values = chart.mark_text(dy=-18, fontWeight='bold').encode(text=alt.Text('Изменение:Q', format='+.2f'))
    st.altair_chart((bars + zero + values).properties(height=305), use_container_width=True)

largest = changes.loc[changes['Изменение'].abs().idxmax()]
delta = largest['Изменение']
if abs(delta) < 0.005:
    st.info('Доли во всех пяти сегментах совпадают с точностью до 0,01 п. п.')
else:
    direction = 'выросла' if delta > 0 else 'снизилась'
    amount = f'{abs(delta):.2f}'.replace('.', ',')
    st.info(f"Сильнее всего изменилась доля объявлений в сегменте «{largest['Цена']} £». "
            f"Она {direction} на **{amount} п. п.**")
st.caption('Сравниваются прогнозы модели за разный период')
with st.expander('Подробное сравнение'):
    st.dataframe(pd.DataFrame({
        'Показатель': names,
        'Базовая': [format_value(v, i == 0) for i, v in enumerate(before)],
        'Новая': [format_value(v, i == 0) for i, v in enumerate(after)],
    }), hide_index=True, width='stretch')
    st.dataframe(changes.rename(columns={
        'Цена': 'Цена, £', 'Базовая': 'Базовая, %', 'Новая': 'Новая, %', 'Изменение': 'Изменение, п. п.'
    }).round(2), hide_index=True, width='stretch')

