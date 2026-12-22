"""Locked data/resource profiles. No TEST construction and no downloads."""
import copy,os
PROFILES={
 'CH_SIMS':{'dataset':'CH_SIMS','TRAIN_N':1368,'VALID_N':456,'audio_dim':33,'vision_dim':709,'audio_length':400,'vision_length':55,'text_length':39,'scale':1.,'bert_language':'chinese','bert_vocab_size':21128,'unimodal_labels_expected':True,
 'raw_SHA256':'c9e20c13ec0454d98bb9c1e520e490c75146bfa2dfeeea78d84de047dbdd442f',
 'description_SHA256':{'train':'2894705983e536e2083f87dc0af7e8bec788569ae674f26ad728119bcad9ce64','valid':'19daa9cd4f7a61ac0dd27883eb895eb83a150882e310f5463eb872d7c3a884c4'},
 'local_raw_path':r'assets/CH_SIMS/unaligned_39.pkl','local_description_dir':r'assets/CH_SIMS/descriptions',
 'raw_candidates':['/root/autodl-fs/MMSA/DMD/dataset/SIMS/unaligned_39.pkl','/root/autodl-fs/MMSA/DMD/dataset/CH-SIMS/unaligned_39.pkl','/root/autodl-fs/MMSA/CH-SIMS/unaligned_39.pkl','/root/autodl-tmp/unaligned_39.pkl']},
 'CH_SIMSV2':{'dataset':'CH_SIMSV2','TRAIN_N':2722,'VALID_N':647,'audio_dim':25,'vision_dim':177,'audio_length':925,'vision_length':232,'text_length':50,'scale':1.,'bert_language':'chinese','bert_vocab_size':21128,'unimodal_labels_expected':True,
 'raw_SHA256':'c5327d86ff1521395935d7b2929a3d3a56a9770a32edeb1feb16eac89177f8c5',
 'description_SHA256':{'train':'849c301657804ecf3d0495b8fa930f93e5e9bcd6a33bf5da0efb4b7a51c49209','valid':'48346460483bce4152a6a6b71d86558c32b3b9c336b159cdae7efd6b8a116168'},
 'local_raw_path':r'assets/CH_SIMSV2/unaligned.pkl','local_description_dir':r'assets/CH_SIMSV2/descriptions',
 'raw_candidates':['autodl-fs/MMSA/DMD/dataset/SIMSV2/unaligned.pkl','/root/autodl-fs/MMSA/CH-SIMSV2/unaligned.pkl','/root/autodl-tmp/unaligned.pkl']},
 'MOSI':{'dataset':'MOSI','TRAIN_N':1284,'VALID_N':229,'audio_dim':5,'vision_dim':20,'audio_length':375,'vision_length':500,'text_length':50,'scale':3.,'bert_language':'english','bert_vocab_size':30522,'unimodal_labels_expected':False,
 'raw_SHA256':'78e0f8b5ef8ff71558e7307848fc1fa929ecb078203f565ab22b9daab2e02524',
 'description_SHA256':{'train':'07b279a2c3d97859a4645e9df0a15c1c3b17c523539ef605cdd0f2704c84f1ad','valid':'303ce4f60caa104854471efdf9ed0968e643cbfc1925c735a8b53764a0fbf9d3'},
 'local_raw_path':r'assets/MOSI/unaligned_50.pkl','local_description_dir':r'assets/MOSI/descriptions',
 'raw_candidates':['/root/autodl-fs/MMSA/DMD/dataset/MOSI/unaligned_50.pkl','/root/autodl-fs/MMSA/CMU-MOSI/unaligned_50.pkl','/root/autodl-fs/MMSA/MOSI/unaligned_50.pkl','/root/autodl-tmp/unaligned_50.pkl']}}

def get_profile(dataset):
 aliases={'sims':'CH_SIMS','sims2':'CH_SIMSV2','mosi':'MOSI','CH-SIMS':'CH_SIMS','CH-SIMSV2':'CH_SIMSV2'};key=aliases.get(dataset,dataset)
 if key not in PROFILES:raise ValueError('Unsupported dataset: '+str(dataset))
 return copy.deepcopy(PROFILES[key])
def bert_candidates(language):
 if language=='chinese':return [os.environ.get('BERT_CHINESE_DIR'),os.environ.get('BERT_DIR'),'/root/autodl-fs/MMSA/bert-base-chinese']
 return [os.environ.get('BERT_ENGLISH_DIR'),'/root/autodl-tmp/bert-base-uncased-official','/root/autodl-fs/MMSA/bert-base-uncased']
