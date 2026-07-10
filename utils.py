import numpy as np


def fetch_time_series(session, tbm_id, start_time, end_time):
    table_name = f'boring_record_{str(tbm_id).zfill(4)}'
    query = f"""
    SELECT record_time, advance_spd, thrust, rotation_spd, torque 
    FROM {table_name}
    WHERE record_time BETWEEN '{start_time}' AND '{end_time}'
    """
    result = session.execute(query)
    return np.array(result.fetchall())