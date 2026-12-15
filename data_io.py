import os
import numpy as np
from tqdm import tqdm
import pickle
from dataclasses import fields
import resonator_class as resonator_class

vna_header = "# Header:freq_Hz,real,imag"

def write_vna_data(output_filename,freqs,z,meta_data = None,save_as_pickle = False):
    if save_as_pickle:
        dict = {'freqs':freqs,'z':z,'meta_data':meta_data}
        with open(output_filename+".p", 'wb') as f:
            pickle.dump(dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        with open(output_filename+".csv",'w') as f:
            #if metadata is not None:
            #    f.write(F"{metadata}\n")
            for f_value, real, imag in list(zip(freqs, np.real(z),np.imag(z))):
                f.write(F"{f_value},{real},{imag}\n")

def read_vna_data(input_filename):
    freqs = []
    real = []
    imag = []
    with open(input_filename, "r") as f:
        raw_lines = [raw_line.strip() for raw_line in f.readlines()]
    for line_index, raw_line in tqdm(list(enumerate(raw_lines)),ascii = True):
        if raw_lines[line_index][0] == "#":
            pass
        else:
            split = raw_lines[line_index].split(",")
            freqs.append(float(split[0]))
            real.append(float(split[1]))
            imag.append(float(split[2]))
            
    return np.asarray(freqs),np.asarray(real+1j*np.asarray(imag))
            
def write_iq_sweep_data(output_filename,freqs,z,meta_data = None):
    iq_dict = {"freqs":freqs,"z":z}
    file_to_write = open(output_filename, "wb")
    pickle.dump(iq_dict, file_to_write)

def read_iq_sweep_data(input_filename):
    with open(input_filename, 'rb') as f:
        data = pickle.load(f)
    return data['freqs'],data['z']

def write_stream_data(output_filename,freqs,z,ttl_data = None,meta_data = None, downsampling = None): # Downsampling added by AnV on 01/19/2024
    stream_dict = {"freqs":freqs,"z":z,"ttl":None,"downsampling":None}
    if ttl_data is not None:
        stream_dict['ttl'] = ttl_data
    if downsampling is not None:
        stream_dict['downsampling'] = downsampling;
    file_to_write = open(output_filename, "wb")
    print(output_filename); 
    pickle.dump(stream_dict, file_to_write)

def read_stream_data(input_filename): # Downsampling option added by AnV on 01/19/2024
    with open(input_filename, 'rb') as f:
        data = pickle.load(f)
        # print(data['downsampling']); just a test
    if 'downsampling' in data.keys():
        if 'ttl' in data.keys():
            return data['freqs'],data['z'],data['ttl'],data['downsampling']
        return data['freqs'],data['z'],data['downsampling']
    else:
        if 'ttl' in data.keys():
            return data['freqs'],data['z'],data['ttl']
        else:
            return data['freqs'],data['z']


def write_filename_set(output_filename,filenames,value_list_1 = None):
    with open(output_filename,'w') as f:
        for k,filename in enumerate(filenames):
            if value_list_1 is not None:
                f.write(filename+","+str(value_list_1[k])+"\n")
            else:
                f.write(filename+"\n")

def read_filename_set(input_filename):
    filenames = []
    value_list_1 = []
    with open(input_filename,'r') as f:
        raw_lines = [raw_line.strip() for raw_line in f.readlines()]
        for line in raw_lines:
            if len(line.split(","))>1:
                filenames.append(line.split(",")[0])
                value_list_1.append(line.split(",")[1])
            else:
                filenames.append(line)
    if len(value_list_1)>0:
        return filenames,value_list_1
    else:
        return filenames
            

def write_resonators_class(output_filename,res_class):
    with open(output_filename,'w') as f:
        # write header
        line = "#"
        for field in fields(resonator_class.resonator):
            line += field.name+","
        line = line[:-1] # strip last comma
        f.write(line+"\n")
        for resonator in res_class.resonators:
            line = ""
            for field in fields(resonator):
                field_str = str(getattr(resonator,field.name))
                if "," in field_str: #handle list of flags
                    field_str = field_str.replace(",","|")
                    field_str = field_str.replace(" ","")
                line += field_str+","
            line = line[:-1] # strip last comma
            f.write(line+"\n")

def _parse_resonator_field(field, value_str):
    '''convert one csv entry back to the type of a resonator field'''
    if 'List' in str(field.type): # flags written as ['a'|'b'], [] or None
        inner = value_str.strip()
        if inner in ("", "None", "[]"):
            return []
        inner = inner[1:-1] if inner.startswith("[") and inner.endswith("]") else inner
        return [item.strip().strip("'\"") for item in inner.split("|") if item.strip()]
    if value_str in ("", "None"):
        return None
    if 'bool' in str(field.type):
        return value_str == "True"
    if 'float' in str(field.type):
        return float(value_str)
    print("type "+str(field.type)+ " not recognized")
    return value_str

def read_resonators_class(input_filename):
    '''
    Read a resonators csv written by write_resonators_class.
    Columns are matched by the header names, so files written before a field was
    added still load (the missing field gets its default).
    '''
    res_class = resonator_class.resonators_class([])
    resonator_fields = {field.name: field for field in fields(resonator_class.resonator)}
    field_names = [field.name for field in fields(resonator_class.resonator)] # used if there is no header
    with open(input_filename,'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line[0] == "#": #header
                field_names = line[1:].split(",")
                unknown = [name for name in field_names if name not in resonator_fields]
                if unknown:
                    print("ignoring unknown columns in "+input_filename+": "+", ".join(unknown))
                continue
            values = {}
            for name, value_str in zip(field_names, line.split(",")):
                if name in resonator_fields:
                    values[name] = _parse_resonator_field(resonator_fields[name], value_str)
            res_class.resonators.append(resonator_class.resonator(**values))
    return res_class


def _toml_value(value):
    '''TOML text for a str, bool, int, float (nan/inf too) or list of those'''
    if isinstance(value, bool) or isinstance(value, np.bool_):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if np.isnan(value):
            return "nan"
        if np.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    text = str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return '"' + text + '"'

def write_metadata_toml(output_filename, metadata):
    '''
    Write metadata = {table name: {key: value}} as a TOML file (read it back with read_metadata_toml).
    Keys with value None are written as comments since TOML has no null.
    '''
    lines = []
    for table, entries in metadata.items():
        lines.append("[" + table + "]")
        for key, value in entries.items():
            if value is None:
                lines.append("# " + key + " = (none)")
            else:
                lines.append(key + " = " + _toml_value(value))
        lines.append("")
    with open(output_filename, "w") as f:
        f.write("\n".join(lines))

def read_metadata_toml(input_filename):
    import tomllib
    with open(input_filename, "rb") as f:
        return tomllib.load(f)
