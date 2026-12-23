import plotly.graph_objects as go
from baseclasses.helper.utilities import get_reference, search_entry_by_id
from nomad import files
from nomad.datamodel.metainfo.basesections import CompositeSystemReference
from nomad.datamodel.metainfo.plot import PlotlyFigure
from nomad.search import search


# get library entry id
def get_entryid(archive, sample_id):  # give it a batch id
    # get al entries related to this batch id

    query = {'results.eln.lab_ids': sample_id}
    search_result = search(
        owner='all', query=query, user_id=archive.metadata.main_author.user_id
    )

    return search_result.data[0]['entry_id']


def set_library_reference(archive, entry, search_id):
    search_result = search_entry_by_id(archive, entry, search_id)
    if len(search_result.data) == 1:
        data = search_result.data[0]
        upload_id, entry_id = data['upload_id'], data['entry_id']
        if (
            'sample' in data['entry_type'].lower()
            or 'library' in data['entry_type'].lower()
        ):
            entry.library_reference = CompositeSystemReference(
                reference=get_reference(upload_id, entry_id)
            )
        if (
            'solution' in data['entry_type'].lower()
            or 'ink' in data['entry_type'].lower()
        ):
            entry.library_reference = CompositeSystemReference(
                reference=get_reference(upload_id, entry_id)
            )


def _units_label(label, quantity):
    """Return 'label (unit)' if the quantity carries units, otherwise 'label'."""
    units = getattr(quantity, 'units', None)
    if units is None:
        return label
    try:
        return f'{label} ({units:~P})'
    except (TypeError, ValueError):
        return label


def _magnitude(values):
    """Strip pint units (if any) so plotly receives plain numbers."""
    return getattr(values, 'magnitude', values)


def make_multi_xy_plot(
    traces,
    title,
    x_label,
    y_label,
    hovermode='x unified',
    yaxis_type=None,
    showlegend=True,
):
    """
    Generic line plot with any number of traces.

    Args:
        traces: iterable of ``(name, x, y)`` tuples. Tuples where ``x`` or ``y`` is
            ``None`` are skipped.
        yaxis_type: e.g. ``'log'`` for a logarithmic y axis.
    """
    fig = go.Figure().update_layout(title_text=title)
    traces = [t for t in traces if t[1] is not None and t[2] is not None]
    if not traces:
        return fig
    for name, x, y in traces:
        fig.add_trace(
            go.Scatter(
                name=name or y_label,
                x=_magnitude(x),
                y=_magnitude(y),
                mode='lines',
                hoverinfo='x+y+name',
            )
        )
    yaxis = {'fixedrange': False, 'title': _units_label(y_label, traces[0][2])}
    if yaxis_type:
        yaxis['type'] = yaxis_type
    fig.update_layout(
        title_text=title,
        xaxis={'fixedrange': False, 'title': _units_label(x_label, traces[0][1])},
        yaxis=yaxis,
        hovermode=hovermode,
        showlegend=showlegend,
    )
    return fig


def make_xy_plot(
    x,
    y,
    title,
    x_label,
    y_label,
    trace_name=None,
    hovermode='x unified',
):
    """Generic single trace line plot for any x/y quantity pair."""
    return make_multi_xy_plot(
        [(trace_name or y_label, x, y)],
        title,
        x_label,
        y_label,
        hovermode=hovermode,
    )


def add_figure(section, fig, label, index=None):
    """Append a plotly figure to the ``figures`` of a ``PlotSection``."""
    section.figures.append(
        PlotlyFigure(
            label=label,
            index=len(section.figures) if index is None else index,
            figure=fig.to_plotly_json(),
        )
    )
